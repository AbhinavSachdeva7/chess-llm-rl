"""Single-pass policy gradients over Kev's discrete distribution of legal moves."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import math
import os
from pathlib import Path
import random
import time
from typing import TYPE_CHECKING, Sequence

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


def _enable_cuda_fast_math() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _length_bucketed_batches(records: list[dict], batch_size: int, shuffle: bool = True) -> list[list[dict]]:
    """Group records by encoded token length to minimize right-padding FLOPs."""
    ordered = sorted(records, key=lambda r: len(r["enc"]["ids"]))
    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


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


def compute_exact_expected_rl_loss(
    logits: torch.Tensor,
    all_rewards: torch.Tensor,
    ref_probs: torch.Tensor | None = None,
    beta: float = 0.02,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Zero-variance exact expected-reward RL loss over all K legal moves plus exact KL."""
    import torch

    if logits.ndim != 1 or all_rewards.ndim != 1 or logits.shape != all_rewards.shape or not logits.numel():
        raise ValueError("Expected matching 1D logits and all_rewards [K]")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    log_probs = logits.log_softmax(dim=0)
    probs = log_probs.exp()
    rewards = all_rewards.detach().to(log_probs)

    exp_reward = (probs.detach() * rewards).sum()
    var_reward = (probs.detach() * (rewards - exp_reward).pow(2)).sum()
    std = var_reward.clamp_min(0.0).sqrt()
    zero_var = std.item() < 1e-8
    if zero_var:
        pg = logits.sum() * 0.0
    else:
        # Dr. GRPO style: avoid dividing by tiny per-position std (prevents gradient blowup
        # on quiet positions and peaky policies). https://arxiv.org/abs/2503.20783
        adv = (rewards - exp_reward).clamp(-3.0, 3.0)
        pg = -(probs * adv).sum()

    entropy = -(probs * log_probs).sum()
    kl = logits.sum() * 0.0
    if ref_probs is not None and beta > 0:
        if ref_probs.shape != logits.shape:
            raise ValueError("Reference probabilities must have one value per legal move")
        ref_log = ref_probs.detach().to(log_probs).clamp_min(torch.finfo(log_probs.dtype).tiny).log()
        kl = (probs * (log_probs - ref_log)).sum()

    loss = pg + beta * kl - entropy_coef * entropy
    return loss, {
        "loss": loss.item(), "expected_reward": exp_reward.item(), "kl": kl.item(),
        "entropy": entropy.item(), "reward_mean": exp_reward.item(),
        "reward_std": std.item(), "zero_var": zero_var,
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

    def _is_cuda(self) -> bool:
        try:
            return next(self.model.parameters()).is_cuda
        except StopIteration:
            return False

    def score_positions_batch(
        self,
        boards: Sequence[chess.Board],
        pgn_sans: Sequence[list[str]],
        arm: str,
        llm_colors: Sequence[bool],
        records_out: list[dict] | None = None,
    ) -> list[tuple[list[str], torch.Tensor, dict]]:
        """Score a wave of boards in one length-sorted batched prefill pass."""
        import torch
        from .prompts import build_kev_record

        if not boards:
            return []
        start = time.perf_counter()
        recs = [
            build_kev_record(bd, pgn, arm, col, self.pgn_max_tokens)
            for bd, pgn, col in zip(boards, pgn_sans, llm_colors, strict=True)
        ]
        if records_out is not None:
            records_out.extend(recs)
        encs = [self.encode(r) for r in recs]

        # Sort by sequence length to eliminate right-padding waste across the wave.
        order = sorted(range(len(encs)), key=lambda i: len(encs[i]["ids"]))
        sorted_encs = [encs[i] for i in order]
        cuda = self._is_cuda()

        self.model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            sorted_logits = self.model.forward_batch(sorted_encs)

        elapsed_each = (time.perf_counter() - start) / len(boards)
        out: list[tuple[list[str], torch.Tensor, dict] | None] = [None] * len(boards)
        for orig_idx, (logits,) in zip(order, sorted_logits, strict=True):
            options = recs[orig_idx]["questions"][0]["options"]
            if not options:
                raise ValueError("Position has no legal moves")
            probs = logits.float().softmax(0).cpu()
            if probs.shape != (len(options),):
                raise ValueError("Kev did not score every legal move")
            out[orig_idx] = (
                options,
                probs,
                {
                    "entropy": torch.special.entr(probs).sum().item(),
                    "top1_prob": probs.max().item(),
                    "latency_s": elapsed_each,
                },
            )
        return [item for item in out if item is not None]

    def score_position(
        self, board: chess.Board, pgn_san: list[str], arm: str, llm_color: bool
    ) -> tuple[list[str], torch.Tensor, dict]:
        return self.score_positions_batch([board], [pgn_san], arm, [llm_color])[0]

    def select_moves_batch(
        self,
        boards: Sequence[chess.Board],
        pgn_sans: Sequence[list[str]],
        arm: str,
        llm_colors: Sequence[bool],
        greedy: bool = True,
        temperature: float = 1.0,
        records_out: list[dict] | None = None,
    ) -> list[tuple[chess.Move, torch.Tensor, dict]]:
        """Select moves for a batch of active games in one GPU forward pass."""
        import torch

        scored = self.score_positions_batch(boards, pgn_sans, arm, llm_colors, records_out=records_out)
        chosen = []
        for board, (options, probs, meta) in zip(boards, scored, strict=True):
            if greedy:
                index = probs.argmax()
            else:
                if temperature <= 0:
                    raise ValueError("Sampling temperature must be positive")
                weights = (probs.clamp_min(1e-12).log() / temperature).softmax(0)
                index = torch.multinomial(weights, 1)
            chosen.append((board.parse_san(options[index.item()]), probs, meta))
        return chosen

    def select_move(
        self, board: chess.Board, pgn_san: list[str], arm: str, llm_color: bool,
        greedy: bool = True, temperature: float = 1.0,
    ) -> tuple[chess.Move, dict]:
        mv, _, meta = self.select_moves_batch(
            [board], [pgn_san], arm, [llm_color], greedy=greedy, temperature=temperature
        )[0]
        return mv, meta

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
    import importlib.util
    import logging
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions

    _enable_cuda_fast_math()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and importlib.util.find_spec("fla") is None:
        logging.getLogger(__name__).warning(
            "flash-linear-attention ('fla') not installed; Qwen3.5 Gated DeltaNet will fall back "
            "to slow PyTorch loops (~6-8x slower). Install flash-linear-attention + causal-conv1d."
        )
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
    """Play n_games in parallel waves using batched Kev forward passes + parallel Stockfish."""
    from .env import ChessEnvironment

    stockfish.set_opponent_elo(curriculum.elo)
    kev_cfg = cfg["kev"]
    sf_cfg = cfg.get("stockfish", {})
    temperature = float(kev_cfg.get("collection_temperature", 1.0))
    wave_size = max(1, int(kev_cfg.get("collection_batch_size", 16)))
    policy.pgn_max_tokens = cfg.get("game", {}).get("pgn_max_tokens")
    policy.model.eval()

    records: list[dict] = []
    all_metrics: list[GameMetrics] = []
    all_results: list[str] = []

    remaining = n_games
    while remaining > 0:
        count = min(wave_size, remaining)
        envs = [ChessEnvironment(cfg, stockfish) for _ in range(count)]
        for env in envs:
            env.reset()

        while any(not env.is_game_over() for env in envs):
            # 1) Advance all Stockfish turns in parallel across the worker pool.
            sf_envs = [env for env in envs if not env.is_game_over() and not env.is_llm_turn()]
            if sf_envs:
                if hasattr(stockfish, "play_batch"):
                    sf_moves = stockfish.play_batch(
                        [e.board for e in sf_envs],
                        time_limit=sf_cfg.get("opponent_time", 0.05),
                        nodes=sf_cfg.get("opponent_nodes"),
                    )
                    for env, mv in zip(sf_envs, sf_moves, strict=True):
                        env.pgn_san.append(env.board.san(mv))
                        env.board.push(mv)
                else:
                    for env in sf_envs:
                        env.apply_stockfish_move()

            # 2) Score all active Kev turns in one batched GPU forward pass.
            kev_envs = [env for env in envs if not env.is_game_over() and env.is_llm_turn()]
            if not kev_envs:
                continue

            wave_recs: list[dict] = []
            chosen = policy.select_moves_batch(
                [e.board for e in kev_envs],
                [e.pgn_san for e in kev_envs],
                arm=kev_envs[0].arm,
                llm_colors=[e.llm_color for e in kev_envs],
                greedy=(temperature == 0),
                temperature=temperature,
                records_out=wave_recs,
            )
            for env, rec, (move, probs, meta) in zip(kev_envs, wave_recs, chosen, strict=True):
                records.append({
                    "fen": env.board.fen(),
                    "record": rec,
                    "collect_probs": probs,
                })
                env.metrics.turn_latencies_s.append(meta["latency_s"])
                if not env.apply_decision_move(move):
                    raise RuntimeError(f"Kev selected an illegal move: {move}")

        all_metrics.extend(env.metrics for env in envs)
        all_results.extend(env.get_result() for env in envs)
        remaining -= count

    return records, all_metrics, all_results


def _cosine_lr_multiplier(
    games_seen: int,
    stage_start: int,
    stage_target: int | None,
    min_lr_ratio: float = 0.1,
) -> float:
    """Smooth cosine decay from 1.0 at stage_start down to min_lr_ratio at stage_target."""
    if stage_target is None or stage_target <= stage_start:
        return 1.0
    progress = min(1.0, max(0.0, (games_seen - stage_start) / (stage_target - stage_start)))
    return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * progress))


def _apply_kev_lr(optimizer, kev: dict, games_seen: int, stage_start: int, stage_target: int | None) -> float:
    """Update AdamW param-group LRs according to config schedule and return current LoRA LR."""
    base_lr = float(kev.get("learning_rate", 2e-5))
    head_lr = float(kev.get("head_learning_rate", base_lr))
    schedule = str(kev.get("lr_schedule", "constant")).lower()
    if schedule == "cosine":
        mult = _cosine_lr_multiplier(
            games_seen, stage_start, stage_target, float(kev.get("min_lr_ratio", 0.1))
        )
    else:
        mult = 1.0
    lrs = (base_lr * mult, head_lr * mult)
    for group, val in zip(optimizer.param_groups, lrs):
        group["lr"] = val
    return lrs[0]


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
        config_hash=compute_config_hash(cfg),
        extra={
            "games_at_level": curriculum._games_at_level,
            "lr_stage_start": state.get("lr_stage_start", 0),
            "lr_stage_target": state.get("lr_stage_target"),
        },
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
    """Collect parallel game waves, batch-score moves via MultiPV Stockfish, then run GPU updates."""
    import chess
    import torch
    from .rewards import compute_move_reward, reward_optimal

    _enable_cuda_fast_math()
    kev, training, sf = cfg["kev"], cfg["training"], cfg.get("stockfish", {})
    batch_size = int(kev.get("batch_size", 8))
    eval_batch_size = max(batch_size, int(kev.get("eval_batch_size", 32)))
    accumulation = int(kev.get("gradient_accumulation_steps", 2))
    generations = int(kev.get("num_generations", 8))
    beta = float(kev.get("beta", 0.02))
    entropy_coef = float(kev.get("entropy_coef", 0.0))
    use_exact = bool(kev.get("use_exact_expected_loss", True))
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

    t_iter = time.perf_counter()
    records, metrics, results = collect_kev_experience(policy, stockfish, cfg, n_games, curriculum)
    if not records:
        return False
    t_collect = time.perf_counter() - t_iter

    # Pre-score all unique FENs across the parallel MultiPV Stockfish pool BEFORE GPU backprop.
    t_sf0 = time.perf_counter()
    multipv_map: dict[str, dict[str, float]] = {}
    if hasattr(stockfish, "score_all_moves_batch"):
        multipv_map = stockfish.score_all_moves_batch(
            [row["fen"] for row in records],
            cache=analysis_cache,
            nodes=sf.get("analyst_nodes", 150_000),
            time_limit=sf.get("analyst_time"),
        )
    t_sf = time.perf_counter() - t_sf0

    model = policy.model
    params = list(model.trainable_parameters())
    cuda = params[0].is_cuda
    for row in records:
        row["enc"] = policy.encode(row["record"])

    def forward(batch: list[dict]) -> list[list[torch.Tensor]]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            return model.forward_batch([row["enc"] for row in batch])

    # Compute frozen reference probabilities at large eval_batch_size (or reuse collection on step 0).
    if beta > 0:
        if state.get("global_step", 0) == 0 and all("collect_probs" in r for r in records):
            for row in records:
                row["ref"] = row["collect_probs"]
        else:
            ref_batches = _length_bucketed_batches(records, eval_batch_size, shuffle=False)
            live = policy.capture_ref_state()
            try:
                model.eval()
                with torch.inference_mode():
                    policy.restore_state(ref_state)
                    for batch in ref_batches:
                        for row, (logits,) in zip(batch, forward(batch), strict=True):
                            row["ref"] = logits.float().softmax(0).cpu()
            finally:
                policy.restore_state(live)
            del live

    batches = _length_bucketed_batches(records, batch_size, shuffle=True)
    analyst = None if multipv_map else stockfish.get_analyst()
    reward_cache: dict[tuple[str, str], float] = {}
    totals = Counter()
    steps = 0

    stage_start = int(state.get("lr_stage_start", 0))
    stage_target = state.get("lr_stage_target", target)
    cur_lr = _apply_kev_lr(optimizer, kev, start, stage_start, stage_target)
    t_gpu0 = time.perf_counter()
    model.train()
    try:
        # Kev's PointerHead applies temperature calibration only in eval mode; match ref logits.
        # https://github.com/jaredpalmer/kev/blob/main/kev/model.py
        model.head.eval()
        for module in model.lm.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        n_groups = max(1, (len(batches) + accumulation - 1) // accumulation)
        for group_idx, offset in enumerate(range(0, len(batches), accumulation)):
            # Interpolate game progress smoothly across optimizer steps within the iteration.
            interp_games = start + (len(results) * group_idx) / n_groups
            cur_lr = _apply_kev_lr(optimizer, kev, interp_games, stage_start, stage_target)
            group = batches[offset : offset + accumulation]
            size = sum(map(len, group))
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                losses = []
                for row, (logits,) in zip(batch, forward(batch), strict=True):
                    board = chess.Board(row["fen"])
                    options = row["record"]["questions"][0]["options"]
                    if logits.shape != (len(options),):
                        raise ValueError("Kev logits do not match the legal options")

                    fen_deltas = multipv_map.get(row["fen"])
                    if use_exact and fen_deltas is not None:
                        all_rewards = []
                        for san in options:
                            uci = board.parse_san(san).uci()
                            delta = fen_deltas.get(uci, -10.0)
                            all_rewards.append(delta + reward_optimal(delta))
                        loss, stats = compute_exact_expected_rl_loss(
                            logits,
                            torch.tensor(all_rewards, device=logits.device, dtype=torch.float32),
                            row.get("ref"),
                            beta,
                            entropy_coef,
                        )
                    else:
                        samples = torch.multinomial(
                            logits.detach().float().softmax(0), generations, replacement=True
                        )
                        rewards = []
                        for index in samples.tolist():
                            move = board.parse_san(options[index])
                            uci = move.uci()
                            if fen_deltas is not None and uci in fen_deltas:
                                delta = fen_deltas[uci]
                                rewards.append(delta + reward_optimal(delta))
                            else:
                                key = (row["fen"], uci)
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
            torch.nn.utils.clip_grad_norm_(
                params, float(kev.get("max_grad_norm", 1.0)), error_if_nonfinite=True
            )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            steps += 1
    finally:
        model.eval()
    t_gpu = time.perf_counter() - t_gpu0
    t_total = time.perf_counter() - t_iter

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
    from .stockfish import difficulty_label

    avg_stats = {k: v / len(records) for k, v in totals.items()}
    games_per_hr = (len(results) / max(1e-6, t_total)) * 3600.0
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(
        f"[kev | {state['games_seen']}/{target} games | {difficulty_label(elo)}] "
        f"W/D/L={results.count('win')}/{results.count('draw')}/{results.count('loss')} "
        f"rew={avg_stats.get('reward_mean', 0.0):+.3f} kl={avg_stats.get('kl', 0.0):.4f} "
        f"ent={avg_stats.get('entropy', 0.0):.2f} lr={cur_lr:.2e} | "
        f"{games_per_hr:.0f} g/hr (col={t_collect:.1f}s sf={t_sf:.1f}s gpu={t_gpu:.1f}s) "
        f"vram={vram_gb:.1f}GB",
        flush=True,
    )
    if wb is not None:
        wb.log({
            **{f"kev/{k}": v for k, v in avg_stats.items()},
            "kev/lr": cur_lr,
            "progress/games_seen": state["games_seen"],
            "progress/global_step": state["global_step"],
            "curriculum/elo": elo,
            "curriculum/win_rate": win_rate,
            "game/legality": sum(m.legal for m in metrics) / len(records),
            "game/wins": results.count("win"),
            "game/draws": results.count("draw"),
            "game/losses": results.count("loss"),
            "perf/collect_s": t_collect,
            "perf/stockfish_s": t_sf,
            "perf/gpu_update_s": t_gpu,
            "perf/games_per_hr": games_per_hr,
            "stockfish/unique_fens": len(multipv_map),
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

    _enable_cuda_fast_math()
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
    ref_anchor = str(kev.get("ref_anchor", "base")).lower()
    if ref_anchor not in ("base", "resume"):
        raise ValueError(f"Unknown kev.ref_anchor: {ref_anchor!r} (expected 'base' or 'resume')")
    use_kl = float(kev.get("beta", 0.02)) > 0
    # Anchor KL either to the untouched base Kev or to the resumed stage checkpoint.
    ref_state = policy.capture_ref_state() if (use_kl and ref_anchor == "base") else None
    model = policy.model
    if resume_from:
        from kev.checkpoint import Checkpoint

        Checkpoint(str(resume_from)).warm_start(model, policy.meta)
    if use_kl and ref_anchor == "resume":
        ref_state = policy.capture_ref_state()
    if kev.get("gradient_checkpointing", False):
        # Frozen base + PEFT LoRA requires input grad hooks when gradient checkpointing is enabled:
        # https://huggingface.co/docs/peft/main/en/developer_guides/troubleshooting#gradient-checkpointing
        if hasattr(model.lm, "config"):
            model.lm.config.use_cache = False
        if hasattr(model.lm, "enable_input_require_grads"):
            model.lm.enable_input_require_grads()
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
    prior_extra = prior.get("extra", {})
    games_seen0 = prior.get("games_seen", 0)
    # Keep cosine progress on mid-stage crash resume; start fresh curve when target_games increases.
    if prior_extra.get("lr_stage_target") == target and "lr_stage_start" in prior_extra:
        lr_stage_start = int(prior_extra["lr_stage_start"])
    else:
        lr_stage_start = games_seen0
    state = {
        "games_seen": games_seen0, "global_step": prior.get("global_step", 0),
        "wandb_run_id": prior.get("wandb_run_id"),
        "last_checkpoint": str(resume_from) if resume_from else None,
        "lr_stage_start": lr_stage_start,
        "lr_stage_target": target,
    }
    sf = cfg.get("stockfish", {})
    stockfish = StockfishManager(
        path=sf.get("path"),
        threads=sf.get("threads", 1),
        hash_mb=sf.get("hash_mb", 64),
        num_workers=sf.get("num_workers"),
    )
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
            # Honor updated config LRs when resuming with retuned hyperparameters.
            head_lr = float(kev.get("head_learning_rate", lr))
            for group, new_lr in zip(optimizer.param_groups, (lr, head_lr)):
                group["lr"] = new_lr
                group["initial_lr"] = new_lr
            if hasattr(scheduler, "base_lrs"):
                scheduler.base_lrs = [lr, head_lr][: len(optimizer.param_groups)]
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
