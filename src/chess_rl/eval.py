"""Complete-game Pre-RL and Post-RL evaluator across heuristic, LLM, and Kev agents."""
from __future__ import annotations

import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import chess

from .env import ChessEnvironment
from .model import get_text_tokenizer
from .prompts import apply_template, build_messages
from .rewards import evaluate_move_delta, parse_legal_move, reward_format
from .stockfish import PositionAnalysisCache, StockfishManager

_PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def _material_balance(board: chess.Board, color: bool) -> float:
    score = 0.0
    for pt, val in _PIECE_VALUES.items():
        score += val * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
    return score


@dataclass
class AgentDecision:
    move: Optional[chess.Move]
    raw_text: str = ""
    legal: bool = False
    format_ok: bool = False
    canonical_san: bool = False
    truncated: bool = False
    latency_s: float = 0.0
    generated_tokens: int = 0
    entropy: Optional[float] = None
    top1_prob: Optional[float] = None


class ChessAgent(Protocol):
    name: str
    model_type: str  # "control" | "llm" | "kev"

    def decide(self, board: chess.Board, pgn_san: list[str], arm: str) -> AgentDecision: ...


class RandomLegalAgent:
    """Control baseline: picks a uniform random legal move."""

    model_type = "control"

    def __init__(self, seed: int = 42, name: str = "random_legal"):
        self.name = name
        self._rng = random.Random(seed)

    def decide(self, board: chess.Board, pgn_san: list[str], arm: str) -> AgentDecision:
        t0 = time.perf_counter()
        legal = list(board.legal_moves)
        mv = self._rng.choice(legal) if legal else None
        san = board.san(mv) if mv else ""
        return AgentDecision(
            move=mv,
            raw_text=f"<move>{san}</move>" if san else "",
            legal=mv is not None,
            format_ok=mv is not None,
            canonical_san=mv is not None,
            latency_s=time.perf_counter() - t0,
        )

    def decide_batch(
        self, boards: Sequence[chess.Board], pgns: Sequence[list[str]], arm: str
    ) -> list[AgentDecision]:
        return [self.decide(b, p, arm) for b, p in zip(boards, pgns, strict=True)]


class MaterialGreedyAgent:
    """Control baseline: 1-ply decision rule maximizing immediate material balance (plus mate)."""

    model_type = "control"

    def __init__(self, seed: int = 42, name: str = "material_1ply"):
        self.name = name
        self._rng = random.Random(seed)

    def decide(self, board: chess.Board, pgn_san: list[str], arm: str) -> AgentDecision:
        t0 = time.perf_counter()
        color = board.turn
        best_val = -1e9
        best_moves: list[chess.Move] = []
        for mv in board.legal_moves:
            b2 = board.copy(stack=False)
            b2.push(mv)
            val = 1000.0 if b2.is_checkmate() else _material_balance(b2, color)
            if val > best_val + 1e-9:
                best_val = val
                best_moves = [mv]
            elif abs(val - best_val) <= 1e-9:
                best_moves.append(mv)
        mv = self._rng.choice(best_moves) if best_moves else None
        san = board.san(mv) if mv else ""
        return AgentDecision(
            move=mv,
            raw_text=f"<move>{san}</move>" if san else "",
            legal=mv is not None,
            format_ok=mv is not None,
            canonical_san=mv is not None,
            latency_s=time.perf_counter() - t0,
        )

    def decide_batch(
        self, boards: Sequence[chess.Board], pgns: Sequence[list[str]], arm: str
    ) -> list[AgentDecision]:
        return [self.decide(b, p, arm) for b, p in zip(boards, pgns, strict=True)]


class LLMChessAgent:
    """Generative LLM wrapper (Qwen3, Gemma 4, etc.) using batched generation across waves."""

    model_type = "llm"

    def __init__(
        self,
        model,
        tok,
        name: str,
        output_mode: str = "move_only",
        use_prefill: bool = True,
        max_new_tokens: int = 24,
        enable_thinking: bool = False,
        pgn_max_tokens: Optional[int] = 512,
    ):
        self.model = model
        self.tok = tok
        self.text_tok = get_text_tokenizer(tok)
        self.name = name
        self.output_mode = output_mode
        self.use_prefill = use_prefill and (output_mode == "move_only")
        self.max_new_tokens = int(max_new_tokens)
        self.enable_thinking = enable_thinking
        self.pgn_max_tokens = pgn_max_tokens
        if hasattr(self.model, "eval"):
            self.model.eval()
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "max_length", None) is not None:
            gen_cfg.max_length = None

    def decide_batch(
        self, boards: Sequence[chess.Board], pgns: Sequence[list[str]], arm: str
    ) -> list[AgentDecision]:
        import torch

        if not boards:
            return []
        t0 = time.perf_counter()
        prefill = "<move>" if self.use_prefill else None
        prompts = [
            apply_template(
                self.tok,
                build_messages(
                    bd, pgn, arm, llm_color=(bd.turn == chess.WHITE),
                    output_mode=self.output_mode, pgn_max_tokens=self.pgn_max_tokens,
                ),
                enable_thinking=self.enable_thinking,
                prefill=prefill,
            )
            for bd, pgn in zip(boards, pgns, strict=True)
        ]

        inputs = self.text_tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            padding_side="left",
        ).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.text_tok.pad_token_id,
        )
        try:
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    stop_strings=["</move>"],
                    tokenizer=self.text_tok,
                    **gen_kwargs,
                )
        except TypeError:
            with torch.inference_mode():
                out = self.model.generate(**inputs, **gen_kwargs)

        elapsed_each = (time.perf_counter() - t0) / len(boards)
        eos_id = self.text_tok.eos_token_id
        pad_id = self.text_tok.pad_token_id
        req_think = self.output_mode == "think_move"

        decisions: list[AgentDecision] = []
        for idx, board in enumerate(boards):
            gen_ids = out[idx][prompt_len:]
            has_eos = eos_id is not None and bool((gen_ids == int(eos_id)).any().item())
            if pad_id is not None:
                non_pad = (gen_ids != pad_id).nonzero(as_tuple=True)[0]
                n_gen = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
            else:
                n_gen = int(gen_ids.shape[0])

            decoded = self.text_tok.decode(gen_ids[:n_gen], skip_special_tokens=True)
            raw = (prefill + decoded) if prefill else decoded
            raw = raw.strip()
            close_idx = raw.lower().find("</move>")
            if close_idx != -1:
                raw = raw[: close_idx + len("</move>")]

            hit_stop = (close_idx != -1) or has_eos
            truncated = (n_gen >= self.max_new_tokens) and not hit_stop

            fmt_ok = reward_format(raw, require_think=req_think, board=board) > 0
            mv = parse_legal_move(raw, board, require_canonical_san=False)
            canon = parse_legal_move(raw, board, require_canonical_san=True) is not None
            decisions.append(
                AgentDecision(
                    move=mv,
                    raw_text=raw,
                    legal=mv is not None,
                    format_ok=fmt_ok,
                    canonical_san=canon,
                    truncated=truncated,
                    latency_s=elapsed_each,
                    generated_tokens=n_gen,
                )
            )
        return decisions

    def decide(self, board: chess.Board, pgn_san: list[str], arm: str) -> AgentDecision:
        return self.decide_batch([board], [pgn_san], arm)[0]


class KevDecisionAgent:
    """Single-pass pointer decision model wrapper (`jaredpalmer/kev-9b` / `kev-4b`)."""

    model_type = "kev"

    def __init__(self, policy_wrapper, name: str = "kev-9b"):
        self.policy = policy_wrapper
        self.name = name

    def decide_batch(
        self, boards: Sequence[chess.Board], pgns: Sequence[list[str]], arm: str
    ) -> list[AgentDecision]:
        if not boards:
            return []
        chosen = self.policy.select_moves_batch(
            boards,
            pgns,
            arm=arm,
            llm_colors=[b.turn == chess.WHITE for b in boards],
            greedy=True,
        )
        out: list[AgentDecision] = []
        for board, (mv, _, meta) in zip(boards, chosen, strict=True):
            san = board.san(mv) if mv else ""
            out.append(
                AgentDecision(
                    move=mv,
                    raw_text=f"<move>{san}</move>" if san else "",
                    legal=mv is not None,
                    format_ok=mv is not None,
                    canonical_san=mv is not None,
                    truncated=False,
                    latency_s=float(meta.get("latency_s", 0.0)),
                    generated_tokens=0,
                    entropy=meta.get("entropy"),
                    top1_prob=meta.get("top1_prob"),
                )
            )
        return out

    def decide(self, board: chess.Board, pgn_san: list[str], arm: str) -> AgentDecision:
        return self.decide_batch([board], [pgn_san], arm)[0]


def _peak_vram_gb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_reserved() / 1e9, 3)
    except Exception:
        pass
    return None


def _call_decide_batch(
    agent: ChessAgent, boards: Sequence[chess.Board], pgns: Sequence[list[str]], arm: str
) -> list[AgentDecision]:
    if hasattr(agent, "decide_batch"):
        return agent.decide_batch(boards, pgns, arm)
    return [agent.decide(b, p, arm) for b, p in zip(boards, pgns, strict=True)]


def evaluate_complete_games(
    agent: ChessAgent,
    stockfish: StockfishManager,
    arm: str = "fen_pgn",
    elos: Sequence[int] = (400, 600, 800),
    games_per_tier: int = 10,
    wave_size: Optional[int] = None,
    max_plies: int = 160,
    opponent_nodes: Optional[int] = 10_000,
    opponent_time: Optional[float] = 0.05,
    analyst_nodes: Optional[int] = 50_000,
    analyst_time: Optional[float] = None,
    compute_acpl: bool = True,
    cache: Optional[PositionAnalysisCache] = None,
    seed: int = 42,
    jsonl_path: Optional[str | Path] = None,
) -> dict:
    """Play color-balanced complete games in parallel waves across Stockfish tiers.

    Batches GPU inference across active games and evaluates in-game ACPL via parallel MultiPV.
    """
    rng = random.Random(seed)
    cache = cache if cache is not None else PositionAnalysisCache()
    eff_wave = games_per_tier if wave_size is None else max(1, int(wave_size))

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    all_game_records: list[dict] = []
    tiers_summary: dict[str, dict] = {}

    overall_cpls: list[float] = []
    overall_latencies: list[float] = []
    overall_entropies: list[float] = []
    overall_top1_probs: list[float] = []
    overall_turns = overall_legal = overall_format = overall_fallback = overall_truncated = 0
    overall_best = overall_near_best = overall_mistakes = overall_blunders = 0
    overall_wins = overall_draws = overall_losses = 0
    overall_strict_wins = overall_strict_draws = overall_strict_losses = 0

    for elo in elos:
        label = stockfish.set_opponent_elo(elo)
        wins = draws = losses = 0
        strict_wins = strict_draws = strict_losses = 0
        tier_turns = tier_legal = tier_format = tier_fallback = tier_truncated = 0
        tier_best = tier_near_best = tier_mistakes = tier_blunders = 0
        tier_cpls: list[float] = []
        tier_lengths: list[int] = []
        tier_latencies: list[float] = []

        # Track (env, meta) across waves so ACPL scoring runs in one parallel MultiPV sweep.
        tier_finished: list[dict] = []

        for wave_start in range(0, games_per_tier, eff_wave):
            count = min(eff_wave, games_per_tier - wave_start)
            slots = []
            for offset in range(count):
                g_idx = wave_start + offset
                llm_color = chess.WHITE if (g_idx % 2 == 0) else chess.BLACK
                cfg = {
                    "training": {"arm": arm},
                    "game": {"max_moves": max_plies},
                    "stockfish": {"opponent_time": opponent_time, "opponent_nodes": opponent_nodes},
                }
                env = ChessEnvironment(cfg, stockfish, tokenizer=None)
                env.reset(llm_color=llm_color)
                slots.append({
                    "game_idx": g_idx,
                    "color": llm_color,
                    "env": env,
                    "had_illegal": False,
                    "turns": 0,
                    "legal": 0,
                    "fallback": 0,
                    "format_ok": 0,
                    "legal_moves_log": [],  # list of (fen, uci) for batched ACPL
                })

            while any(not s["env"].is_game_over() for s in slots):
                sf_slots = [s for s in slots if not s["env"].is_game_over() and not s["env"].is_llm_turn()]
                if sf_slots:
                    if hasattr(stockfish, "play_batch"):
                        mvs = stockfish.play_batch(
                            [s["env"].board for s in sf_slots],
                            time_limit=opponent_time,
                            nodes=opponent_nodes,
                        )
                        for s, mv in zip(sf_slots, mvs, strict=True):
                            s["env"].pgn_san.append(s["env"].board.san(mv))
                            s["env"].board.push(mv)
                    else:
                        for s in sf_slots:
                            s["env"].apply_stockfish_move()

                ag_slots = [s for s in slots if not s["env"].is_game_over() and s["env"].is_llm_turn()]
                if not ag_slots:
                    continue

                decisions = _call_decide_batch(
                    agent,
                    [s["env"].board for s in ag_slots],
                    [s["env"].pgn_san for s in ag_slots],
                    arm=arm,
                )
                for s, dec in zip(ag_slots, decisions, strict=True):
                    env = s["env"]
                    s["turns"] += 1
                    tier_turns += 1
                    overall_turns += 1
                    tier_latencies.append(dec.latency_s)
                    overall_latencies.append(dec.latency_s)
                    if dec.entropy is not None:
                        overall_entropies.append(dec.entropy)
                    if dec.top1_prob is not None:
                        overall_top1_probs.append(dec.top1_prob)
                    if dec.format_ok:
                        s["format_ok"] += 1
                        tier_format += 1
                        overall_format += 1
                    if dec.truncated:
                        tier_truncated += 1
                        overall_truncated += 1

                    if dec.legal and dec.move is not None:
                        if compute_acpl:
                            s["legal_moves_log"].append((env.board.fen(), dec.move.uci()))
                        env.apply_decision_move(dec.move)
                        s["legal"] += 1
                        tier_legal += 1
                        overall_legal += 1
                    else:
                        s["had_illegal"] = True
                        s["fallback"] += 1
                        tier_fallback += 1
                        overall_fallback += 1
                        env.apply_random_fallback(rng=rng)

            tier_finished.extend(slots)

        # Batch-score exact played (fen, uci) moves in parallel with dedicated per-move node budget.
        pair_deltas: dict[tuple[str, str], float] = {}
        fallback_analyst = None
        if compute_acpl:
            all_pairs = [pair for s in tier_finished for pair in s["legal_moves_log"]]
            if all_pairs and hasattr(stockfish, "score_moves_batch"):
                pair_deltas = stockfish.score_moves_batch(
                    all_pairs, cache=cache, nodes=analyst_nodes, time_limit=analyst_time
                )
            elif all_pairs:
                fallback_analyst = stockfish.get_analyst()

        for s in tier_finished:
            env = s["env"]
            game_cpls: list[float] = []
            if compute_acpl:
                for fen, uci in s["legal_moves_log"]:
                    if (fen, uci) in pair_deltas:
                        delta = pair_deltas[(fen, uci)]
                    else:
                        bd = chess.Board(fen)
                        delta = evaluate_move_delta(
                            chess.Move.from_uci(uci),
                            bd,
                            fallback_analyst or stockfish.get_analyst(),
                            cache=cache,
                            nodes=analyst_nodes,
                            time_limit=analyst_time,
                        )
                    cpl = round(-delta * 100.0, 2)
                    game_cpls.append(cpl)
                    tier_cpls.append(cpl)
                    overall_cpls.append(cpl)
                    if cpl <= 1e-6:
                        tier_best += 1
                        overall_best += 1
                    if cpl < 10.0:
                        tier_near_best += 1
                        overall_near_best += 1
                    if cpl >= 100.0:
                        tier_mistakes += 1
                        overall_mistakes += 1
                    if cpl >= 300.0:
                        tier_blunders += 1
                        overall_blunders += 1

            res = env.get_result()
            strict_res = "loss" if s["had_illegal"] else res
            tier_lengths.append(len(env.pgn_san))
            if res == "win":
                wins += 1
                overall_wins += 1
            elif res == "draw":
                draws += 1
                overall_draws += 1
            else:
                losses += 1
                overall_losses += 1

            if strict_res == "win":
                strict_wins += 1
                overall_strict_wins += 1
            elif strict_res == "draw":
                strict_draws += 1
                overall_strict_draws += 1
            else:
                strict_losses += 1
                overall_strict_losses += 1

            all_game_records.append(
                {
                    "game_id": f"{label}_g{s['game_idx']:03d}",
                    "agent": agent.name,
                    "arm": arm,
                    "elo_key": elo,
                    "difficulty_label": label,
                    "color": "white" if s["color"] == chess.WHITE else "black",
                    "result": res,
                    "strict_result": strict_res,
                    "score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[res],
                    "strict_score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[strict_res],
                    "plies": len(env.pgn_san),
                    "agent_turns": s["turns"],
                    "legal_turns": s["legal"],
                    "fallback_turns": s["fallback"],
                    "format_ok_turns": s["format_ok"],
                    "game_acpl": round(statistics.mean(game_cpls), 2) if game_cpls else None,
                    "pgn_san": list(env.pgn_san),
                }
            )

        n_g = max(1, wins + draws + losses)
        t_denom = max(1, tier_turns)
        l_denom = max(1, len(tier_cpls))
        tiers_summary[label] = {
            "elo_key": elo,
            "difficulty_label": label,
            "games": n_g,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": round((wins + 0.5 * draws) / n_g, 4),
            "strict_score": round((strict_wins + 0.5 * strict_draws) / n_g, 4),
            "legality_rate": round(tier_legal / t_denom, 4),
            "format_rate": round(tier_format / t_denom, 4),
            "fallback_rate": round(tier_fallback / t_denom, 4),
            "truncation_rate": round(tier_truncated / t_denom, 4),
            "acpl": round(statistics.mean(tier_cpls), 2) if tier_cpls else None,
            "median_cpl": round(statistics.median(tier_cpls), 2) if tier_cpls else None,
            "best_move_rate": round(tier_best / l_denom, 4) if tier_cpls else 0.0,
            "within_10cp_rate": round(tier_near_best / l_denom, 4) if tier_cpls else 0.0,
            "mistake_100cp_rate": round(tier_mistakes / l_denom, 4) if tier_cpls else None,
            "blunder_300cp_rate": round(tier_blunders / l_denom, 4) if tier_cpls else None,
            "avg_plies": round(statistics.mean(tier_lengths), 1) if tier_lengths else 0.0,
            "moves_per_sec": round(tier_turns / max(1e-6, sum(tier_latencies)), 2),
        }
        acpl_val = tiers_summary[label]["acpl"]
        acpl_str = f"{acpl_val:.1f}" if acpl_val is not None else "N/A"
        print(
            f"  [{agent.name} | {arm} | {label}] score={tiers_summary[label]['score']:.2f} "
            f"strict={tiers_summary[label]['strict_score']:.2f} "
            f"legal={tiers_summary[label]['legality_rate']*100:.0f}% acpl={acpl_str}",
            flush=True,
        )

    if jsonl_path is not None:
        jp = Path(jsonl_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with open(jp, "w", encoding="utf-8") as f:
            for rec in all_game_records:
                f.write(json.dumps(rec) + "\n")

    total_games = max(1, overall_wins + overall_draws + overall_losses)
    t_all = max(1, overall_turns)
    l_all = max(1, len(overall_cpls))
    return {
        "schema_version": 2,
        "agent": agent.name,
        "model_type": agent.model_type,
        "arm": arm,
        "games_per_tier": games_per_tier,
        "total_games": overall_wins + overall_draws + overall_losses,
        "overall_score": round((overall_wins + 0.5 * overall_draws) / total_games, 4),
        "overall_strict_score": round((overall_strict_wins + 0.5 * overall_strict_draws) / total_games, 4),
        "legality_rate": round(overall_legal / t_all, 4),
        "format_rate": round(overall_format / t_all, 4),
        "fallback_rate": round(overall_fallback / t_all, 4),
        "truncation_rate": round(overall_truncated / t_all, 4),
        "acpl": round(statistics.mean(overall_cpls), 2) if overall_cpls else None,
        "median_cpl": round(statistics.median(overall_cpls), 2) if overall_cpls else None,
        "best_move_rate": round(overall_best / l_all, 4) if overall_cpls else 0.0,
        "within_10cp_rate": round(overall_near_best / l_all, 4) if overall_cpls else 0.0,
        "mistake_100cp_rate": round(overall_mistakes / l_all, 4) if overall_cpls else None,
        "blunder_300cp_rate": round(overall_blunders / l_all, 4) if overall_cpls else None,
        "moves_per_sec": round(overall_turns / max(1e-6, sum(overall_latencies)), 2),
        "mean_entropy": round(statistics.mean(overall_entropies), 4) if overall_entropies else None,
        "mean_top1_prob": round(statistics.mean(overall_top1_probs), 4) if overall_top1_probs else None,
        "peak_vram_gb": _peak_vram_gb(),
        "tiers": tiers_summary,
        "per_game_scores": [g["score"] for g in all_game_records],
        "per_game_acpls": [g["game_acpl"] for g in all_game_records if g["game_acpl"] is not None],
    }


def _bootstrap_diff_ci(
    xs: Sequence[float],
    ys: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[Optional[float], list[Optional[float]]]:
    if not xs or not ys:
        return None, [None, None]
    rng = random.Random(seed)
    nx, ny = len(xs), len(ys)
    mean_diff = round(statistics.mean(ys) - statistics.mean(xs), 3)
    boot = sorted(
        (sum(ys[rng.randrange(ny)] for _ in range(ny)) / ny)
        - (sum(xs[rng.randrange(nx)] for _ in range(nx)) / nx)
        for _ in range(n_bootstrap)
    )
    return mean_diff, [
        round(boot[int(0.025 * n_bootstrap)], 3),
        round(boot[int(0.975 * n_bootstrap)], 3),
    ]


def compare_game_results(
    baseline: dict,
    post_rl: dict,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare complete-game benchmark before and after RL with bootstrap 95% CIs."""
    score_delta, score_ci = _bootstrap_diff_ci(
        baseline.get("per_game_scores", []),
        post_rl.get("per_game_scores", []),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    acpl_delta, acpl_ci = _bootstrap_diff_ci(
        baseline.get("per_game_acpls", []),
        post_rl.get("per_game_acpls", []),
        n_bootstrap=n_bootstrap,
        seed=seed + 1,
    )
    return {
        "baseline_agent": baseline.get("agent"),
        "post_rl_agent": post_rl.get("agent"),
        "arm": post_rl.get("arm"),
        "baseline_score": baseline.get("overall_score"),
        "post_rl_score": post_rl.get("overall_score"),
        "score_delta": score_delta,
        "score_delta_ci95": score_ci,
        "baseline_acpl": baseline.get("acpl"),
        "post_rl_acpl": post_rl.get("acpl"),
        "acpl_delta": acpl_delta,
        "acpl_delta_ci95": acpl_ci,
        "legality_delta": round(
            (post_rl.get("legality_rate") or 0.0) - (baseline.get("legality_rate") or 0.0), 4
        ),
        "within_10cp_delta": round(
            (post_rl.get("within_10cp_rate") or 0.0) - (baseline.get("within_10cp_rate") or 0.0), 4
        ),
    }


def format_baseline_table(game_summaries: Sequence[dict]) -> str:
    """Render a compact Markdown table comparing complete-game results across models and arms."""
    header = (
        "| Agent | Arm | Score ↑ | Strict ↑ | Legal% | ACPL ↓ | ≤10cp% ↑ | Blunder% ↓ | Moves/s | Tier Breakdown |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    rows = [header, sep]
    for s in game_summaries:
        acpl = f"{s['acpl']:.1f}" if s.get("acpl") is not None else "N/A"
        bl = f"{s['blunder_300cp_rate']*100:.1f}%" if s.get("blunder_300cp_rate") is not None else "N/A"
        tier_str = ", ".join(
            f"{lbl}:{t['score']:.2f}" for lbl, t in s.get("tiers", {}).items()
        )
        rows.append(
            f"| {s['agent']} | {s['arm']} | {s['overall_score']:.3f} | "
            f"{s['overall_strict_score']:.3f} | {s['legality_rate']*100:.1f}% | "
            f"{acpl} | {s['within_10cp_rate']*100:.1f}% | {bl} | "
            f"{s['moves_per_sec']:.2f} | {tier_str} |"
        )
    return "\n".join(rows)
