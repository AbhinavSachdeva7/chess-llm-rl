"""Single-pass policy gradients over Kev's discrete distribution of legal moves."""
from __future__ import annotations

import argparse
import os
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import (
    CheckpointMetadata,
    compute_config_hash,
    load_checkpoint_state,
    resolve_latest_checkpoint,
    save_checkpoint_atomic,
)

if TYPE_CHECKING:
    import chess
    import torch

    from .curriculum import Curriculum
    from .env import GameMetrics
    from .stockfish import PositionAnalysisCache, StockfishManager


def compute_discrete_grpo_loss(
    logits: torch.Tensor,
    sampled_indices: torch.Tensor,
    rewards: torch.Tensor,
    ref_probs: torch.Tensor | None = None,
    beta: float = 0.02,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Discrete GRPO policy-gradient loss over G sampled moves plus exact KL over all K moves."""
    import torch

    if logits.ndim != 1 or rewards.ndim != 1 or sampled_indices.shape != rewards.shape or not rewards.numel():
        raise ValueError("Expected logits [K] and matching nonempty sampled_indices and rewards [G]")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    log_probs = logits.log_softmax(dim=0)
    probs = log_probs.exp()
    rewards = rewards.detach().to(log_probs)
    mean = rewards.mean()
    std = rewards.std() if rewards.numel() > 1 else rewards.new_zeros(())
    zero_var = std.item() < 1e-8
    advantages = torch.zeros_like(rewards) if zero_var else (rewards - mean) / (std + 1e-8)
    pg = -(advantages * log_probs[sampled_indices]).mean()
    entropy = -(probs * log_probs).sum()
    kl = logits.new_zeros(())
    if ref_probs is not None and beta > 0:
        if ref_probs.shape != logits.shape:
            raise ValueError("Reference probabilities must have one value per legal move")
        ref_log = ref_probs.detach().to(log_probs).clamp_min(torch.finfo(log_probs.dtype).tiny).log()
        kl = (probs * (log_probs - ref_log)).sum()
    loss = pg + beta * kl - entropy_coef * entropy
    return loss, {
        "loss": loss.item(), "pg_loss": pg.item(), "kl": kl.item(), "entropy": entropy.item(),
        "reward_mean": mean.item(), "reward_std": std.item(), "zero_var": zero_var,
    }


class KevPolicyWrapper:
    def __init__(self, tok, model, max_state: int = 1024, max_branch: int = 2048):
        self.tok = tok
        self.model = model
        self.max_state = max_state
        self.max_branch = max_branch
        self.pgn_max_tokens = None
        self.meta = None

    def encode(self, record: dict):
        return self.model.encode(
            self.tok, record, max_state=self.max_state, max_branch=self.max_branch
        )

    def score_position(
        self, board: chess.Board, pgn_san: list[str], arm: str, llm_color: bool
    ) -> tuple[list[str], torch.Tensor, dict]:
        import torch
        from .prompts import build_kev_record

        start = time.perf_counter()
        record = build_kev_record(board, pgn_san, arm, llm_color, self.pgn_max_tokens)
        options = record["questions"][0]["options"]
        if not options:
            raise ValueError("Position has no legal moves")
        with torch.no_grad():
            probs = self.model.probs(self.encode(record))[0].float().cpu()
        if probs.shape != (len(options),):
            raise ValueError("Kev did not score every legal move")
        return options, probs, {
            "entropy": torch.special.entr(probs).sum().item(),
            "top1_prob": probs.max().item(),
            "latency_s": time.perf_counter() - start,
        }

    def select_move(
        self, board: chess.Board, pgn_san: list[str], arm: str, llm_color: bool,
        greedy: bool = True, temperature: float = 1.0,
    ) -> tuple[chess.Move, dict]:
        import torch

        options, probs, meta = self.score_position(board, pgn_san, arm, llm_color)
        if greedy:
            index = probs.argmax()
        else:
            if temperature <= 0:
                raise ValueError("Sampling temperature must be positive")
            weights = (probs.log() / temperature).softmax(0)
            index = torch.multinomial(weights, 1)
        return board.parse_san(options[index.item()]), meta

    def capture_ref_state(self) -> dict:
        """Copy trainable parameters only. Keep both snapshots off the GPU."""
        return {name: param.detach().to("cpu", copy=True)
                for name, param in self.model.named_parameters() if param.requires_grad}

    def restore_state(self, state_dict: dict) -> None:
        import torch

        live = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        if live.keys() != state_dict.keys() or any(live[k].shape != v.shape for k, v in state_dict.items()):
            raise ValueError("Snapshot does not match the trainable adapter and head")
        with torch.no_grad():
            for name, param in live.items():
                param.copy_(state_dict[name])


def load_kev_policy(
    model_name: str = "jaredpalmer/kev-9b",
    device: str | None = None,
    trainable: bool = False,
    max_state: int = 1024,
    max_branch: int = 2048,
) -> KevPolicyWrapper:
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = Checkpoint(model_name)
    tok, model = ck.load(device, LoadOptions(dtype=torch.bfloat16, merge=not trainable))
    if trainable:
        # PEFT loads inference adapters frozen. Keep small trainable weights in FP32.
        model.lm.requires_grad_(False)
        for name, param in model.lm.named_parameters():
            if "lora_" in name:
                param.data = param.data.float()
                param.requires_grad_(True)
        if not any(p.requires_grad for p in model.lm.parameters()):
            raise ValueError(f"No LoRA parameters found in {model_name}")
        model.head.float().requires_grad_(True)
    policy = KevPolicyWrapper(tok, model, max_state, max_branch)
    policy.meta = ck.meta
    return policy


def collect_kev_experience(
    policy: KevPolicyWrapper, stockfish: StockfishManager, cfg: dict,
    n_games: int, curriculum: Curriculum,
) -> tuple[list[dict], list[GameMetrics], list[str]]:
    from .env import ChessEnvironment
    from .prompts import build_kev_record

    stockfish.set_opponent_elo(curriculum.elo)
    env = ChessEnvironment(cfg, stockfish)
    temperature = float(cfg["kev"].get("collection_temperature", 1.0))
    policy.pgn_max_tokens = cfg.get("game", {}).get("pgn_max_tokens")
    policy.model.eval()
    records, metrics, results = [], [], []
    for _ in range(n_games):
        env.reset()
        while not env.is_game_over():
            if not env.is_llm_turn():
                env.apply_stockfish_move()
                continue
            args = (env.board, env.pgn_san, env.arm, env.llm_color)
            move, meta = policy.select_move(*args, greedy=temperature == 0, temperature=temperature)
            record = build_kev_record(*args, policy.pgn_max_tokens)
            records.append({"fen": env.board.fen(), "record": record})
            env.metrics.turn_latencies_s.append(meta["latency_s"])
            if not env.apply_decision_move(move):
                raise RuntimeError(f"Kev selected an illegal move: {move}")
        metrics.append(env.metrics)
        results.append(env.get_result())
    return records, metrics, results


def _save_kev_checkpoint(
    policy: KevPolicyWrapper, optimizer, scheduler, cfg: dict, curriculum: Curriculum, state: dict,
) -> Path:
    import torch
    from kev.checkpoint import write_meta

    def write(tmp: Path) -> None:
        policy.model.lm.save_pretrained(str(tmp))
        policy.tok.save_pretrained(str(tmp))
        head = {k: v.cpu() for k, v in policy.model.head.state_dict().items()}
        write_meta(tmp, replace(policy.meta, head=head, temperature=policy.model.head.temperature))
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, tmp / "trainer_state.pt")

    metadata = CheckpointMetadata(
        model_type="kev", model_name=cfg["kev"]["model_name"], arm=cfg["training"]["arm"],
        games_seen=state["games_seen"], global_step=state["global_step"],
        elo=curriculum.elo, window=list(curriculum._results), wandb_run_id=state.get("wandb_run_id"),
        config_hash=compute_config_hash(cfg), extra={"games_at_level": curriculum._games_at_level},
    )
    return save_checkpoint_atomic(
        cfg["paths"]["checkpoints"], state["games_seen"], write, metadata,
        drive_dir=cfg["paths"].get("drive_checkpoints"),
        hf_repo=os.environ.get("HF_REPO"), hf_token=os.environ.get("HF_TOKEN"),
        strict_upload=cfg["training"].get("strict_upload", False),
    )


def train_kev_iteration(
    policy: KevPolicyWrapper, optimizer, scheduler, ref_state: dict | None,
    stockfish: StockfishManager, analysis_cache: PositionAnalysisCache, cfg: dict,
    curriculum: Curriculum, state: dict, wb,
) -> bool:
    """Collect games, then update once per accumulation group, including the short tail."""
    import chess
    import torch
    from .rewards import compute_move_reward

    kev, training, sf = cfg["kev"], cfg["training"], cfg.get("stockfish", {})
    batch_size = int(kev.get("batch_size", 1))
    accumulation = int(kev.get("gradient_accumulation_steps", 1))
    generations = int(kev.get("num_generations", 8))
    beta = float(kev.get("beta", 0.02))
    entropy_coef = float(kev.get("entropy_coef", 0.0))
    every = int(training.get("checkpoint_every", 1))
    start = state.get("games_seen", 0)
    n_games = int(training["games_per_iteration"])
    target = training.get("target_games")
    if target is not None:
        n_games = min(n_games, int(target) - start)
    if min(batch_size, accumulation, generations, every) < 1:
        raise ValueError("Batch size, accumulation, generations and checkpoint interval must be positive")
    if beta > 0 and ref_state is None:
        raise ValueError("A frozen reference snapshot is required when beta > 0")
    records, metrics, results = collect_kev_experience(policy, stockfish, cfg, n_games, curriculum)
    if not records:
        return False

    random.shuffle(records)
    model = policy.model
    params = list(model.trainable_parameters())
    cuda = params[0].is_cuda
    batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
    for row in records:
        row["enc"] = policy.encode(row["record"])

    def forward(batch: list[dict]) -> list[list[torch.Tensor]]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            return model.forward_batch([row["enc"] for row in batch])

    if beta > 0:
        live = policy.capture_ref_state()
        try:
            with torch.no_grad():
                policy.restore_state(ref_state)
                for batch in batches:
                    for row, (logits,) in zip(batch, forward(batch), strict=True):
                        row["ref"] = logits.float().softmax(0).cpu()
        finally:
            policy.restore_state(live)
        del live

    analyst = stockfish.get_analyst()
    reward_cache = {}
    totals = Counter()
    steps = 0
    model.train()
    try:
        # Kev's PointerHead applies temperature calibration only in eval mode; match ref logits.
        # https://github.com/jaredpalmer/kev/blob/main/kev/model.py
        model.head.eval()
        for module in model.lm.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        for offset in range(0, len(batches), accumulation):
            group = batches[offset:offset + accumulation]
            size = sum(map(len, group))
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                losses = []
                for row, (logits,) in zip(batch, forward(batch), strict=True):
                    board = chess.Board(row["fen"])
                    options = row["record"]["questions"][0]["options"]
                    if logits.shape != (len(options),):
                        raise ValueError("Kev logits do not match the legal options")
                    samples = torch.multinomial(logits.detach().float().softmax(0), generations,
                                                replacement=True)
                    rewards = []
                    for index in samples.tolist():
                        move = board.parse_san(options[index])
                        key = (row["fen"], move.uci())
                        if key not in reward_cache:
                            reward_cache[key], _ = compute_move_reward(
                                move, board, analyst, cache=analysis_cache,
                                nodes=sf.get("analyst_nodes"), time_limit=sf.get("analyst_time"),
                            )
                        rewards.append(reward_cache[key])
                    loss, stats = compute_discrete_grpo_loss(
                        logits, samples, torch.tensor(rewards, device=logits.device),
                        row.get("ref"), beta, entropy_coef,
                    )
                    losses.append(loss)
                    totals.update(stats)
                (torch.stack(losses).sum() / size).backward()
            torch.nn.utils.clip_grad_norm_(params, float(kev.get("max_grad_norm", 1.0)),
                                           error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            steps += 1
    finally:
        model.eval()

    state["games_seen"] = start + len(results)
    state["global_step"] = state.get("global_step", 0) + steps
    for result in results:
        curriculum.record(result)
    elo, win_rate = curriculum.elo, curriculum.win_rate()
    if curriculum.should_advance():
        curriculum.advance()
    if state["games_seen"] // every > start // every or state["games_seen"] == target:
        path = _save_kev_checkpoint(policy, optimizer, scheduler, cfg, curriculum, state)
        state["last_checkpoint"] = str(path)
    if wb is not None:
        wb.log({
            **{f"kev/{k}": v / len(records) for k, v in totals.items()},
            "progress/games_seen": state["games_seen"], "progress/global_step": state["global_step"],
            "curriculum/elo": elo, "curriculum/win_rate": win_rate,
            "game/legality": sum(m.legal for m in metrics) / len(records),
            "game/wins": results.count("win"), "game/draws": results.count("draw"),
            "game/losses": results.count("loss"), "stockfish/unique_moves": len(reward_cache),
        })
    return True


def train_kev_main(
    config_path: str | Path | dict = "config.yaml",
    resume_from: str | Path | None = None,
    *,
    cfg: dict | None = None,
) -> dict:
    """Run from YAML or a notebook dictionary. Pass 'latest' to search configured mirrors."""
    import torch
    from .curriculum import Curriculum
    from .stockfish import PositionAnalysisCache, StockfishManager, difficulty_label

    if cfg is None:
        if isinstance(config_path, dict):
            cfg = config_path
        else:
            import yaml

            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    kev, training, paths = cfg["kev"], cfg["training"], cfg["paths"]
    target = int(os.environ.get("TARGET_GAMES", training.get("target_games", 180)))
    cfg = {**cfg, "training": {**training, "target_games": target}}
    if resume_from == "latest":
        resume_from = resolve_latest_checkpoint(
            paths["checkpoints"], paths.get("drive_checkpoints"), os.environ.get("HF_REPO"),
            os.environ.get("HF_TOKEN"), download_dir=paths["checkpoints"],
        )
    prior = {}
    if resume_from:
        prior = load_checkpoint_state(
            resume_from, expected_arm=training["arm"], expected_model=kev["model_name"],
            expected_model_type="kev",
        )
        if not (Path(resume_from) / "trainer_state.pt").is_file():
            raise FileNotFoundError(Path(resume_from) / "trainer_state.pt")

    seed = int(training.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    policy = load_kev_policy(
        kev["model_name"], trainable=True, max_state=int(kev.get("max_state", 1024)),
        max_branch=int(kev.get("max_branch", 2048)),
    )
    # Always freeze the original policy before loading any learned weights.
    ref_state = policy.capture_ref_state() if float(kev.get("beta", 0.02)) > 0 else None
    model = policy.model
    if resume_from:
        from kev.checkpoint import Checkpoint

        Checkpoint(str(resume_from)).warm_start(model, policy.meta)
    if kev.get("gradient_checkpointing", False):
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lr = float(kev.get("learning_rate", 2e-5))
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.lm.parameters() if p.requires_grad], "lr": lr},
        {"params": model.head.parameters(), "lr": float(kev.get("head_learning_rate", lr))},
    ], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    curriculum = Curriculum(**cfg.get("curriculum", {}))
    curriculum.elo = prior.get("elo", curriculum.elo)
    for result in prior.get("window", []):
        curriculum.record(result)
    curriculum._games_at_level = prior.get("extra", {}).get("games_at_level", curriculum._games_at_level)
    state = {
        "games_seen": prior.get("games_seen", 0), "global_step": prior.get("global_step", 0),
        "wandb_run_id": prior.get("wandb_run_id"),
        "last_checkpoint": str(resume_from) if resume_from else None,
    }
    sf = cfg.get("stockfish", {})
    stockfish = StockfishManager(path=sf.get("path"), threads=sf.get("threads", 1),
                                 hash_mb=sf.get("hash_mb", 64))
    wb = None
    try:
        tracking = cfg.get("wandb", {})
        if tracking.get("mode", "disabled") != "disabled":
            import wandb

            wb = wandb.init(project=tracking.get("project", "chess-llm-rl"), mode=tracking["mode"],
                            id=state["wandb_run_id"], resume="allow", config=cfg)
            state["wandb_run_id"] = wb.id
        if resume_from:
            saved = torch.load(Path(resume_from) / "trainer_state.pt", map_location="cpu", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            random.setstate(saved["python_rng"])
            torch.set_rng_state(saved["torch_rng"])
            if saved["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            del saved
        cache = PositionAnalysisCache()
        while state["games_seen"] < target:
            if not train_kev_iteration(
                policy, optimizer, scheduler, ref_state, stockfish, cache, cfg, curriculum, state, wb,
            ):
                raise RuntimeError("No Kev decisions collected. Check games_per_iteration and max_moves.")
    finally:
        stockfish.close()
        if wb is not None:
            wb.finish()
    return {**state, "final_elo": curriculum.elo, "difficulty_label": difficulty_label(curriculum.elo),
            "win_rate": curriculum.win_rate()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", help="Checkpoint directory or 'latest'")
    args = parser.parse_args()
    print(train_kev_main(args.config, args.resume))
