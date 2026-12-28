"""Generative LLM GRPO training loop (`python -m chess_rl.train --config config.yaml`)."""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Optional

import chess
import torch
import yaml

from .checkpoint import compute_config_hash, load_checkpoint_state, save_checkpoint_atomic
from .curriculum import Curriculum
from .env import ChessEnvironment, GameMetrics
from .model import get_text_tokenizer
from .prompts import apply_template
from .rewards import compute_reward
from .stockfish import PositionAnalysisCache, StockfishManager, difficulty_label


def _generate_batch(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int,
    prefill: Optional[str] = None,
) -> list[tuple[str, bool]]:
    """Greedy-decode a batch of prompts. Returns list of `(response_text, was_truncated)`."""
    text_tok = get_text_tokenizer(tok)
    inputs = text_tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
        padding_side="left",
    ).to(model.device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=text_tok.pad_token_id,
    )
    try:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                stop_strings=["</move>"],
                tokenizer=text_tok,
                **gen_kwargs,
            )
    except TypeError:
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    eos_id = text_tok.eos_token_id
    pad_id = text_tok.pad_token_id

    results: list[tuple[str, bool]] = []
    for i in range(len(prompts)):
        gen_ids = out[i][prompt_len:]
        if pad_id is not None:
            non_pad = (gen_ids != pad_id).nonzero(as_tuple=True)[0]
            actual_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
        else:
            actual_len = int(gen_ids.shape[0])

        decoded = text_tok.decode(gen_ids[:actual_len], skip_special_tokens=True)
        raw = (prefill + decoded) if prefill else decoded
        raw = raw.strip()
        close_idx = raw.lower().find("</move>")
        if close_idx != -1:
            raw = raw[: close_idx + len("</move>")]

        hit_eos = eos_id is not None and actual_len > 0 and int(gen_ids[actual_len - 1].item()) == int(eos_id)
        truncated = (actual_len >= max_new_tokens) and (close_idx == -1) and (not hit_eos)
        results.append((raw, truncated))

    return results


def collect_game_experience(
    model,
    tok,
    stockfish: StockfishManager,
    cfg: dict,
    n_games: int,
    curriculum: Curriculum,
):
    """Play n_games in parallel waves using greedy decoding, collecting unique move prompts."""
    from datasets import Dataset

    grpo = cfg["grpo"]
    prompt_cfg = cfg.get("prompts", {})
    output_mode = prompt_cfg.get("output_mode", "move_only")
    use_prefill = bool(prompt_cfg.get("use_prefill", output_mode == "move_only")) and (output_mode == "move_only")
    enable_thinking = bool(prompt_cfg.get("enable_thinking", False))
    prefill = "<move>" if use_prefill else None

    max_new = grpo.get("max_collection_length", grpo["max_completion_length"])
    batch_size = grpo.get("collection_batch_size", 4)

    samples: list[dict] = []
    per_game_metrics: list[GameMetrics] = []
    per_game_results: list[str] = []

    stockfish.set_opponent_elo(curriculum.elo)

    remaining = n_games
    while remaining > 0:
        wave_count = min(batch_size, remaining)
        envs = [ChessEnvironment(cfg, stockfish, tokenizer=tok) for _ in range(wave_count)]
        for env in envs:
            env.reset()

        while any(not env.is_game_over() for env in envs):
            sf_envs = [env for env in envs if not env.is_game_over() and not env.is_llm_turn()]
            if sf_envs:
                if hasattr(stockfish, "play_batch"):
                    sf_cfg = cfg.get("stockfish", {})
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

            llm_idx = [i for i, env in enumerate(envs) if not env.is_game_over() and env.is_llm_turn()]
            if not llm_idx:
                continue

            prompts_to_gen: list[str] = []
            metas_to_gen: list[dict] = []
            for i in llm_idx:
                legal_san = sorted(envs[i].board.san(mv) for mv in envs[i].board.legal_moves)
                fen = envs[i].board.fen()
                msgs = envs[i].get_messages()
                prompt_str = apply_template(
                    tok,
                    msgs,
                    enable_thinking=enable_thinking,
                    prefill=prefill,
                )
                prompts_to_gen.append(prompt_str)
                metas_to_gen.append(
                    {
                        "idx": i,
                        "fen": fen,
                        "legal_san": legal_san,
                        "prompt_str": prompt_str,
                    }
                )

            responses = _generate_batch(model, tok, prompts_to_gen, max_new, prefill=prefill)

            for (resp, truncated), meta in zip(responses, metas_to_gen):
                i = meta["idx"]
                env = envs[i]
                # Keep position in dataset; TRL masks truncated training rollouts via
                # mask_truncated_completions: https://huggingface.co/docs/trl/main/en/grpo_trainer
                samples.append(
                    {
                        "prompt": meta["prompt_str"],
                        "fen": meta["fen"],
                        "legal_moves_san": meta["legal_san"],
                    }
                )
                if truncated:
                    env.record_truncated_fallback()
                    ok = False
                else:
                    ok = env.apply_llm_move(resp, require_think=(output_mode == "think_move"))

                if not ok:
                    env.apply_random_fallback()

        print(f"[wave] finished batch of {wave_count} games ({difficulty_label(curriculum.elo)})")
        per_game_metrics.extend(env.metrics for env in envs)
        per_game_results.extend(env.get_result() for env in envs)
        remaining -= wave_count

    return Dataset.from_list(samples), per_game_metrics, per_game_results


def make_chess_reward_func(
    stockfish: StockfishManager,
    cfg: dict,
    cache: Optional[PositionAnalysisCache] = None,
):
    analyst = stockfish.get_analyst()
    cache = cache if cache is not None else PositionAnalysisCache()
    prompt_cfg = cfg.get("prompts", {})
    output_mode = prompt_cfg.get("output_mode", "move_only")
    use_prefill = bool(prompt_cfg.get("use_prefill", output_mode == "move_only")) and (output_mode == "move_only")
    prefill = "<move>" if use_prefill else ""
    require_think = output_mode == "think_move"

    sf_cfg = cfg.get("stockfish", {})
    analyst_nodes = sf_cfg.get("analyst_nodes")
    analyst_time = sf_cfg.get("analyst_time")

    def chess_reward_func(completions, **kwargs) -> list[float]:
        fens = kwargs.get("fen")
        if fens is None or len(fens) != len(completions):
            raise ValueError(
                f"GRPO reward callback expected matching 'fen' column: "
                f"got {None if fens is None else len(fens)} fens for {len(completions)} completions."
            )
        # Pre-score all unique FENs in parallel MultiPV so compute_reward hits cache.
        if hasattr(stockfish, "score_all_moves_batch"):
            stockfish.score_all_moves_batch(
                fens, cache=cache, nodes=analyst_nodes or 150_000, time_limit=analyst_time
            )
        rewards = []
        for i, comp in enumerate(completions):
            text = comp[0].get("content", "") if isinstance(comp, list) else str(comp)
            if prefill and not text.lstrip().lower().startswith("<move>"):
                text = prefill + text
            close_idx = text.lower().find("</move>")
            if close_idx != -1:
                text = text[: close_idx + len("</move>")]
            board = chess.Board(fens[i])
            rewards.append(
                compute_reward(
                    text,
                    board,
                    analyst,
                    require_think=require_think,
                    cache=cache,
                    nodes=analyst_nodes,
                    time_limit=analyst_time,
                )
            )
        return rewards

    return chess_reward_func


def validate_grpo_batching(per_device_bs: int, grad_accum: int, num_generations: int) -> None:
    eff = per_device_bs * grad_accum
    if eff % num_generations != 0:
        raise ValueError(
            f"Effective generation batch (per_device_train_batch_size={per_device_bs} * "
            f"gradient_accumulation_steps={grad_accum} = {eff}) must be divisible by "
            f"num_generations={num_generations}."
        )


def _save_llm_checkpoint(model, tok, cfg: dict, state: dict, curriculum: Curriculum) -> Path:
    def _write(tmp_dir: Path) -> None:
        model.save_pretrained(str(tmp_dir))
        tok.save_pretrained(str(tmp_dir))

    payload = {
        "schema_version": 2,
        "model_type": "llm",
        "model_name": cfg["model"]["name"],
        "arm": cfg["training"]["arm"],
        "games_seen": state["games_seen"],
        "elo": curriculum.elo,
        "difficulty_label": difficulty_label(curriculum.elo),
        "window": list(curriculum._results),
        "global_step": state.get("global_step", 0),
        "wandb_run_id": state.get("wandb_run_id"),
        "config_hash": compute_config_hash(cfg),
    }
    return save_checkpoint_atomic(
        base_dir=cfg["paths"]["checkpoints"],
        games_seen=state["games_seen"],
        save_fn=_write,
        state=payload,
        drive_dir=cfg.get("paths", {}).get("drive_checkpoints"),
        hf_repo=os.environ.get("HF_REPO"),
        hf_token=os.environ.get("HF_TOKEN"),
    )


def train_iteration(
    model,
    tok,
    stockfish: StockfishManager,
    analysis_cache: PositionAnalysisCache,
    cfg: dict,
    curriculum: Curriculum,
    state: dict,
    wb,
) -> bool:
    """Run one collect -> GRPO update iteration. Commits progress ONLY after trainer.train() succeeds."""
    from trl import GRPOConfig, GRPOTrainer

    n_games = cfg["training"]["games_per_iteration"]
    dataset, metrics_list, results = collect_game_experience(
        model, tok, stockfish, cfg, n_games, curriculum,
    )
    if len(dataset) == 0:
        print("[train] empty dataset collected; skipping update without advancing progress")
        return False

    grpo_cfg = cfg["grpo"]
    per_device_bs = int(grpo_cfg["per_device_train_batch_size"])
    grad_accum = int(grpo_cfg.get("gradient_accumulation_steps", 1))
    num_gens = int(grpo_cfg["num_generations"])
    validate_grpo_batching(per_device_bs, grad_accum, num_gens)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    grpo_kwargs = dict(
        output_dir=str(Path(cfg["paths"]["checkpoints"]) / "grpo_runtime"),
        num_generations=num_gens,
        max_completion_length=int(grpo_cfg["max_completion_length"]),
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(grpo_cfg["learning_rate"]),
        beta=float(grpo_cfg["beta"]),
        temperature=float(grpo_cfg.get("temperature", 1.0)),
        num_train_epochs=1,
        logging_steps=1,
        report_to=["wandb"] if wb is not None else [],
        save_strategy="no",
        remove_unused_columns=False,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
    )
    # Optional TRL >= 0.28 GRPOConfig flags: https://huggingface.co/docs/trl/main/en/grpo_trainer
    import inspect

    sig = inspect.signature(GRPOConfig.__init__)
    if "mask_truncated_completions" in sig.parameters:
        grpo_kwargs["mask_truncated_completions"] = bool(grpo_cfg.get("mask_truncated_completions", True))
    if "loss_type" in sig.parameters and grpo_cfg.get("loss_type"):
        grpo_kwargs["loss_type"] = grpo_cfg["loss_type"]
    if "use_vllm" in sig.parameters:
        grpo_kwargs["use_vllm"] = bool(grpo_cfg.get("use_vllm", False))

    args = GRPOConfig(**grpo_kwargs)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[make_chess_reward_func(stockfish, cfg, cache=analysis_cache)],
        args=args,
        train_dataset=dataset,
    )
    train_out = trainer.train()

    state["games_seen"] += n_games
    state["global_step"] = state.get("global_step", 0) + int(getattr(train_out, "global_step", 0))
    for r in results:
        curriculum.record(r)

    if wb is not None:
        base_games = state["games_seen"] - n_games
        for offset, (m, r) in enumerate(zip(metrics_list, results), start=1):
            wb.log(
                {
                    "game/result": {"win": 1, "draw": 0, "loss": -1}[r],
                    "game/legality": m.legality_rate,
                    "game/format_rate": m.format_rate,
                    "game/fallback_rate": m.fallback_rate,
                    "game/truncated": m.truncated,
                    "curriculum/elo": curriculum.elo,
                    "curriculum/win_rate": curriculum.win_rate(),
                    "progress/games_seen": base_games + offset,
                    "stockfish/cache_hits": analysis_cache.hits,
                }
            )

    if curriculum.should_advance():
        curriculum.advance()

    ckpt_every = cfg["training"]["checkpoint_every"]
    if state["games_seen"] // ckpt_every > state.get("last_ckpt_bucket", -1):
        state["last_ckpt_bucket"] = state["games_seen"] // ckpt_every
        _save_llm_checkpoint(model, tok, cfg, state, curriculum)

    return True


def main(config_path: str | dict, resume_from: Optional[str] = None) -> dict:
    if isinstance(config_path, dict):
        cfg = config_path
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    prior = {}
    if resume_from:
        prior = load_checkpoint_state(
            resume_from,
            expected_arm=cfg["training"]["arm"],
            expected_model=cfg["model"]["name"],
            expected_model_type="llm",
            strict=True,
        )

    from .model import load_model

    model_cfg = cfg["model"]
    grpo_cfg = cfg["grpo"]
    model, tok = load_model(
        model_name=model_cfg["name"],
        max_seq_length=int(model_cfg["max_seq_length"]),
        load_in_4bit=model_cfg.get("load_in_4bit"),
        lora_r=int(model_cfg.get("lora_r", 32)),
        lora_alpha=int(model_cfg.get("lora_alpha", 64)),
        fast_inference=bool(grpo_cfg.get("use_vllm", False)),
        gpu_memory_utilization=float(grpo_cfg.get("gpu_memory_utilization", 0.70)),
        attach_lora=True,
        seed=seed,
    )

    if resume_from:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as _load_safetensors

        adapter_path = Path(resume_from) / "adapter_model.safetensors"
        if not adapter_path.exists():
            raise FileNotFoundError(f"adapter_model.safetensors not found in {resume_from}")
        sd = _load_safetensors(str(adapter_path))
        set_peft_model_state_dict(model, sd)

    sf_cfg = cfg.get("stockfish", {})
    stockfish = StockfishManager(
        path=sf_cfg.get("path"),
        threads=int(sf_cfg.get("threads", 1)),
        hash_mb=int(sf_cfg.get("hash_mb", 64)),
        seed=seed,
        num_workers=sf_cfg.get("num_workers"),
    )
    analysis_cache = PositionAnalysisCache()

    cur_cfg = cfg["curriculum"]
    curriculum = Curriculum(
        start_elo=prior.get("elo", cur_cfg["start_elo"]),
        step=cur_cfg["step"],
        win_rate_threshold=cur_cfg["win_rate_threshold"],
        min_games_at_level=cur_cfg["min_games_at_level"],
        window=cur_cfg["window"],
        max_elo=cur_cfg.get("max_elo", 3000),
    )
    for r in prior.get("window", []):
        curriculum.record(r)

    state = {
        "games_seen": prior.get("games_seen", 0),
        "global_step": prior.get("global_step", 0),
        "wandb_run_id": prior.get("wandb_run_id"),
        "last_ckpt_bucket": prior.get("games_seen", 0) // cfg["training"]["checkpoint_every"],
    }

    wb = None
    wb_mode = cfg.get("wandb", {}).get("mode", "online")
    if wb_mode != "disabled":
        import wandb

        wb = wandb.init(
            project=cfg["wandb"].get("project", "chess-llm-rl"),
            mode=wb_mode,
            id=state.get("wandb_run_id"),
            resume="allow" if state.get("wandb_run_id") else None,
            config=cfg,
        )
        state["wandb_run_id"] = wb.id

    target_games = int(os.environ.get("TARGET_GAMES", str(cfg["training"].get("target_games", 180))))
    completed_cleanly = False
    try:
        while state["games_seen"] < target_games:
            train_iteration(model, tok, stockfish, analysis_cache, cfg, curriculum, state, wb)
        completed_cleanly = True
    finally:
        if completed_cleanly:
            _save_llm_checkpoint(model, tok, cfg, state, curriculum)
        stockfish.close()
        if wb is not None:
            wb.finish()

    return {
        "games_seen": state["games_seen"],
        "final_elo": curriculum.elo,
        "difficulty_label": difficulty_label(curriculum.elo),
        "win_rate": curriculum.win_rate(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    main(args.config, args.resume)
