"""Prompt and record builders for FEN-only and FEN+PGN arms (LLMs + Kev decision models)."""
from __future__ import annotations

from typing import Optional

import chess


def format_pgn(pgn_san: list[str], max_plies: Optional[int] = None) -> str:
    """Format flat SAN moves as PGN, keeping the latest `max_plies` half-moves when capped."""
    if not pgn_san:
        return ""

    start = 0
    if max_plies is not None and max_plies > 0 and len(pgn_san) > max_plies:
        start = len(pgn_san) - max_plies

    parts: list[str] = []
    for i in range(start, len(pgn_san)):
        move = pgn_san[i]
        move_num = i // 2 + 1
        if i % 2 == 0:
            parts.append(f"{move_num}. {move}")
        else:
            if parts:
                parts[-1] = parts[-1] + f" {move}"
            else:
                parts.append(f"{move_num}... {move}")

    rendered = " ".join(parts)
    if start > 0:
        return f"... {rendered}"
    return rendered


def _pgn_ply_budget(pgn_max_tokens: Optional[int]) -> Optional[int]:
    """Heuristic ply cap (~4 tokens/ply) derived from `game.pgn_max_tokens`."""
    if pgn_max_tokens is None or pgn_max_tokens <= 0:
        return None
    return max(8, int(pgn_max_tokens // 4))


def build_position_block(
    board: chess.Board,
    pgn_san: list[str],
    arm: str,
    include_legal_moves: bool = True,
    pgn_max_tokens: Optional[int] = None,
) -> str:
    """Build the shared board-state block used by both LLM prompts and Kev decision states."""
    if arm not in ("fen_only", "fen_pgn"):
        raise ValueError(f"arm must be 'fen_only' or 'fen_pgn', got {arm!r}")

    fen = board.fen()
    lines: list[str] = []
    if arm == "fen_pgn":
        max_plies = _pgn_ply_budget(pgn_max_tokens)
        pgn = format_pgn(pgn_san, max_plies=max_plies) or "(no moves yet)"
        lines.append(f"Game so far: {pgn}")
    lines.append(f"Position (FEN): {fen}")
    if include_legal_moves:
        legal = ",".join(sorted(board.san(m) for m in board.legal_moves))
        lines.append(f"Legal moves: {legal}")
    return "\n".join(lines)


def build_messages(
    board: chess.Board,
    pgn_san: list[str],
    arm: str,
    llm_color: bool,
    output_mode: str = "move_only",
    pgn_max_tokens: Optional[int] = None,
) -> list[dict]:
    """Build user chat message for `fen_only` or `fen_pgn` in `move_only` / `think_move` mode."""
    if output_mode not in ("move_only", "think_move"):
        raise ValueError(f"output_mode must be 'move_only' or 'think_move', got {output_mode!r}")

    color_str = "White" if llm_color else "Black"
    if output_mode == "move_only":
        instructions = (
            f"You are a chess engine playing as {color_str}. "
            "Respond ONLY with your chosen legal move wrapped in <move>SAN</move> tags. "
            "Do not include explanations or extra text. Example: <move>Nf3</move>"
        )
    else:
        instructions = (
            f"You are a chess engine playing as {color_str}. "
            "Think step by step inside <think>...</think>, then respond with your move in <move>SAN</move>. "
            "Example: <think>The queen is attacked.</think><move>Nf3</move>."
        )

    position_block = build_position_block(
        board,
        pgn_san,
        arm,
        include_legal_moves=True,
        pgn_max_tokens=pgn_max_tokens,
    )
    user_content = f"{instructions}\n\n{position_block}\nYour move:"
    return [{"role": "user", "content": user_content}]


def build_kev_record(
    board: chess.Board,
    pgn_san: list[str],
    arm: str,
    llm_color: bool,
    pgn_max_tokens: Optional[int] = None,
) -> dict:
    """Build a Kev decision record (`state` + legal-move pointer options).
    Schema: https://github.com/jaredpalmer/kev/blob/main/kev/model.py
    """
    color_str = "White" if llm_color else "Black"
    legal_san = sorted(board.san(m) for m in board.legal_moves)
    state_block = build_position_block(
        board,
        pgn_san,
        arm,
        include_legal_moves=False,
        pgn_max_tokens=pgn_max_tokens,
    )
    state_text = f"Side to move: {color_str}\n{state_block}"
    instr = f"You are playing chess as {color_str}. Select the strongest legal move."
    return {
        "state": state_text,
        "questions": [
            {
                "instr": instr,
                "options": legal_san,
                "label": 0,
            }
        ],
    }


def apply_template(
    tok,
    messages: list[dict],
    enable_thinking: bool = False,
    prefill: Optional[str] = None,
) -> str:
    """Apply the tokenizer's chat template and optional assistant prefill (e.g. '<move>')."""
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        rendered = tok.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        # Older/custom tokenizers that do not accept enable_thinking.
        rendered = tok.apply_chat_template(messages, **kwargs)

    if prefill:
        rendered = rendered + prefill
    return rendered
