import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import chess
import pytest

from chess_rl.checkpoint import (
    CheckpointMetadata,
    compute_config_hash,
    load_checkpoint_state,
    resolve_latest_checkpoint,
    save_checkpoint_atomic,
)
from chess_rl.curriculum import Curriculum
from chess_rl.env import ChessEnvironment, play_full_game
from chess_rl.eval import (
    MaterialGreedyAgent,
    RandomLegalAgent,
    compare_game_results,
    evaluate_complete_games,
    format_baseline_table,
)
from chess_rl.prompts import apply_template, build_kev_record, build_messages, format_pgn
from chess_rl.rewards import (
    compute_move_reward,
    compute_reward,
    parse_legal_move,
    reward_format,
    reward_legality,
    reward_optimal,
    reward_strategic,
)
from chess_rl.stockfish import PositionAnalysisCache, StockfishManager, difficulty_label


# --- reward_format ---

def test_reward_format_valid_think_move():
    assert reward_format("<think>ok</think><move>Nf3</move>", require_think=True) == 0.2
    assert reward_format("<think>x</think><move>exd5</move>", require_think=True) == 0.2
    assert reward_format("<think>x</think><move>a8=Q+</move>", require_think=True) == 0.2
    assert reward_format("<think>x</think><move>Nbd2</move>", require_think=True) == 0.2
    assert reward_format("<think>x</think><move>Qxh7#</move>", require_think=True) == 0.2


def test_reward_format_valid_castling_including_check_and_mate():
    for mv in ("O-O", "O-O+", "O-O#", "O-O-O", "O-O-O+", "O-O-O#"):
        assert reward_format(f"<think>x</think><move>{mv}</move>", require_think=True) == 0.2
        assert reward_format(f"<move>{mv}</move>", require_think=False) == 0.2


def test_reward_format_move_only_rejects_chatter_and_multiple_tags():
    assert reward_format("<move>Nf3</move>", require_think=False) == 0.2
    assert reward_format("I think Nf3 is best. <move>Nf3</move>", require_think=False) == -1.0
    assert reward_format("<move>e4</move><move>d4</move>", require_think=False) == -1.0
    assert reward_format("<think>x</think><move>e4</move><move>d4</move>", require_think=True) == -1.0


def test_reward_format_rejects_uci_and_false_checkmate():
    b = chess.Board()
    assert reward_format("<move>e2e4</move>", require_think=False, board=b) == -1.0
    assert reward_format("<move>e4#</move>", require_think=False, board=b) == -1.0
    assert reward_format("<move>e4</move>", require_think=False, board=b) == 0.2


def test_reward_format_missing_or_wrong_order():
    assert reward_format("<move>Nf3</move>", require_think=True) == -1.0
    assert reward_format("<think>x<move>Nf3</move>", require_think=True) == -1.0
    assert reward_format("<think>x</think>Nf3", require_think=True) == -1.0
    assert reward_format("<move>Nf3</move><think>x</think>", require_think=True) == -1.0
    assert reward_format("I play e4", require_think=True) == -1.0
    assert reward_format("", require_think=False) == -1.0


# --- reward_legality & null-move guard ---

def test_reward_legality_legal_and_illegal():
    b = chess.Board()
    assert reward_legality("<think>x</think><move>e4</move>", b) == 0.5
    assert reward_legality("<move>e4</move>", b) == 0.5
    assert reward_legality("e4", b) == 0.5
    assert reward_legality("<move>e5</move>", b) == -5.0
    assert reward_legality("<move>e2e4</move>", b) == -5.0
    assert reward_legality("<move>--</move>", b) == -5.0
    assert reward_legality("<move>e4</move><move>d4</move>", b) == -5.0
    assert parse_legal_move("<move>--</move>", b) is None


# --- reward_strategic & oracle failure surfacing ---

def _make_zero_delta_analyst(mock_analyst):
    calls = {"n": 0}

    def analyse(board, limit=None, **kw):
        calls["n"] += 1
        info = {"score": MagicMock()}
        info["score"].relative.score = MagicMock(
            return_value=50 if calls["n"] == 1 else -50
        )
        return info

    mock_analyst.analyse.side_effect = analyse
    return mock_analyst


def test_reward_strategic_best_and_worse(mock_analyst):
    _make_zero_delta_analyst(mock_analyst)
    assert reward_strategic("<think>t</think><move>e4</move>", chess.Board(), mock_analyst) == 0.0

    mock_analyst.analyse.side_effect = None
    info = {"score": MagicMock()}
    info["score"].relative.score = MagicMock(return_value=100)
    mock_analyst.analyse.return_value = info
    r = reward_strategic("<move>e4</move>", chess.Board(), mock_analyst)
    assert r is not None and -10.0 <= r < 0.0


def test_reward_strategic_rejects_null_move_without_calling_analyst(mock_analyst):
    r = reward_strategic("<move>--</move>", chess.Board(), mock_analyst)
    assert r is None
    mock_analyst.analyse.assert_not_called()


def test_reward_strategic_surfaces_analyst_failure():
    failing = MagicMock()
    failing.analyse.side_effect = RuntimeError("engine crashed")
    with pytest.raises(RuntimeError, match="engine crashed"):
        compute_reward("<move>e4</move>", chess.Board(), failing, require_think=False)


def test_position_analysis_cache_deduplicates_pre_and_post(mock_analyst):
    _make_zero_delta_analyst(mock_analyst)
    cache = PositionAnalysisCache()
    b = chess.Board()
    mv = b.parse_san("e4")

    r1, d1 = compute_move_reward(mv, b, mock_analyst, cache=cache, nodes=1000)
    r2, d2 = compute_move_reward(mv, b, mock_analyst, cache=cache, nodes=1000)
    assert (r1, d1) == (r2, d2) == (1.0, 0.0)
    assert mock_analyst.analyse.call_count == 2
    assert cache.hits == 2


# --- reward_optimal & compute_reward ---

def test_reward_optimal():
    assert reward_optimal(0.0) == 1.0
    assert reward_optimal(-0.05) == 1.0
    assert reward_optimal(-0.1) == 0.0
    assert reward_optimal(None) == 0.0


def test_compute_reward_modes(mock_analyst):
    _make_zero_delta_analyst(mock_analyst)
    b = chess.Board()
    assert compute_reward("<move>e4</move>", b, mock_analyst, require_think=False) == pytest.approx(1.7)

    _make_zero_delta_analyst(mock_analyst)
    assert compute_reward("<think>best</think><move>e4</move>", b, mock_analyst, require_think=True) == pytest.approx(1.7)

    assert compute_reward("<think>t</think><move>e5</move>", b, mock_analyst, require_think=True) == pytest.approx(-4.8)


# --- prompts & Kev record ---

def test_prompts_move_only_and_think_move():
    b = chess.Board()
    m_only = build_messages(b, [], "fen_only", llm_color=True, output_mode="move_only")
    assert "<move>SAN</move>" in m_only[0]["content"]
    assert "Game so far" not in m_only[0]["content"]

    m_think = build_messages(b, ["e4", "e5"], "fen_pgn", llm_color=True, output_mode="think_move")
    assert "<think>" in m_think[0]["content"]
    assert "1. e4 e5" in m_think[0]["content"]


def test_pgn_truncation_keeps_recent_moves():
    # 40 plies (20 full moves), truncate to last 4 plies (moves 19 & 20)
    moves = [f"m{i}" for i in range(40)]
    rendered = format_pgn(moves, max_plies=4)
    assert rendered.startswith("... ")
    assert "m0" not in rendered
    assert "19. m36 m37 20. m38 m39" in rendered


def test_apply_template_prefill():
    tok = MagicMock()
    tok.apply_chat_template.return_value = "<|im_start|>assistant\n"
    out = apply_template(tok, [{"role": "user", "content": "hi"}], enable_thinking=False, prefill="<move>")
    assert out == "<|im_start|>assistant\n<move>"


def test_build_kev_record_matches_legal_moves_and_arm():
    b = chess.Board()
    rec_fen = build_kev_record(b, [], "fen_only", llm_color=True)
    assert "Game so far" not in rec_fen["state"]
    assert "Position (FEN):" in rec_fen["state"]
    assert rec_fen["questions"][0]["options"] == sorted(b.san(m) for m in b.legal_moves)

    rec_pgn = build_kev_record(b, ["e4", "e5"], "fen_pgn", llm_color=False)
    assert "Game so far: 1. e4 e5" in rec_pgn["state"]
    assert "Black" in rec_pgn["questions"][0]["instr"]


# --- env & curriculum ---

def test_env_plays_full_game_and_tracks_metrics(mock_stockfish):
    cfg = {
        "training": {"arm": "fen_only"},
        "prompts": {"output_mode": "move_only"},
        "game": {"max_moves": 6},
        "stockfish": {"opponent_time": 0.05},
    }
    env = ChessEnvironment(cfg, mock_stockfish, tokenizer=None)
    env.reset(llm_color=chess.WHITE)

    def gen(messages):
        mv = next(iter(env.board.legal_moves))
        return f"<move>{env.board.san(mv)}</move>"

    result, metrics = play_full_game(env, gen)
    assert result in {"win", "loss", "draw"}
    assert metrics.total_llm_turns == metrics.legal > 0
    assert metrics.format_rate == 1.0
    assert metrics.legality_rate == 1.0


def test_curriculum_respects_max_elo_cap():
    c = Curriculum(start_elo=2800, step=400, win_rate_threshold=0.6, min_games_at_level=2, window=5, max_elo=3000)
    c.record("win")
    c.record("win")
    assert c.should_advance()
    assert c.advance() == 3000
    c.record("win")
    c.record("win")
    assert not c.should_advance()


# --- checkpointing ---

def test_checkpoint_atomic_save_drive_mirror_and_validation(tmp_path):
    local = tmp_path / "local"
    drive = tmp_path / "drive"
    meta = CheckpointMetadata(
        model_type="kev",
        model_name="jaredpalmer/kev-9b",
        arm="fen_pgn",
        games_seen=24,
        elo=600,
        window=["win", "loss"],
        config_hash=compute_config_hash({"a": 1}),
    )
    saved = save_checkpoint_atomic(
        local,
        24,
        lambda d: (d / "weights.bin").write_bytes(b"ok"),
        meta,
        drive_dir=drive,
    )
    assert saved.exists()
    assert (drive / "ckpt_games_000024" / "weights.bin").read_bytes() == b"ok"

    loaded = load_checkpoint_state(saved, expected_arm="fen_pgn", expected_model="jaredpalmer/kev-9b", expected_model_type="kev")
    assert loaded["games_seen"] == 24
    assert resolve_latest_checkpoint(local_dir=local, drive_dir=drive) == saved

    with pytest.raises(ValueError, match="arm mismatch"):
        load_checkpoint_state(saved, expected_arm="fen_only")


# --- complete-game eval & delta comparison ---

def test_complete_game_eval_and_delta_with_mock_stockfish(mock_stockfish, tmp_path):
    mock_stockfish.set_opponent_elo.side_effect = lambda elo: difficulty_label(elo)
    analyst = mock_stockfish.get_analyst.return_value
    info = {"score": MagicMock()}
    info["score"].relative.score = MagicMock(return_value=0)
    analyst.analyse.return_value = info

    rand_agent = RandomLegalAgent(seed=1)
    mat_agent = MaterialGreedyAgent(seed=1)

    res1 = evaluate_complete_games(
        rand_agent,
        mock_stockfish,
        arm="fen_only",
        elos=(400,),
        games_per_tier=2,
        max_plies=8,
        compute_acpl=True,
        jsonl_path=tmp_path / "rand.jsonl",
    )
    res2 = evaluate_complete_games(
        mat_agent,
        mock_stockfish,
        arm="fen_only",
        elos=(400,),
        games_per_tier=2,
        max_plies=8,
        compute_acpl=True,
    )
    assert res1["total_games"] == 2
    assert res1["legality_rate"] == 1.0
    assert (tmp_path / "rand.jsonl").exists()
    table = format_baseline_table([res1, res2])
    assert "random_legal" in table and "material_1ply" in table
    delta = compare_game_results(res1, res2, n_bootstrap=100)
    assert delta["baseline_agent"] == "random_legal"
    assert delta["post_rl_agent"] == "material_1ply"


# --- Kev discrete GRPO loss (CPU torch if available) ---

def test_kev_discrete_grpo_loss_gradients_and_kl():
    torch = pytest.importorskip("torch")
    from chess_rl.kev_rl import compute_discrete_grpo_loss

    logits = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    ref_probs = torch.tensor([0.5, 0.25, 0.25])
    samples = torch.tensor([0, 1, 2, 0])
    rewards = torch.tensor([1.0, -2.0, -5.0, 1.0])

    loss, stats = compute_discrete_grpo_loss(logits, samples, rewards, ref_probs=ref_probs, beta=0.05)
    loss.backward()
    assert not stats["zero_var"]
    assert stats["kl"] > 0.0
    # Best move (index 0) gets negative gradient (probability increases); worst (index 2) gets positive gradient.
    assert logits.grad[0].item() < 0.0 < logits.grad[2].item()

    # Zero-variance group produces zero policy gradient
    logits2 = torch.tensor([0.1, -0.1], requires_grad=True)
    loss2, stats2 = compute_discrete_grpo_loss(logits2, torch.tensor([0, 1]), torch.tensor([0.5, 0.5]), beta=0.0)
    assert stats2["zero_var"] is True
    assert loss2.item() == pytest.approx(0.0)


def test_kev_exact_expected_rl_loss_and_batch_scoring():
    torch = pytest.importorskip("torch")
    from chess_rl.kev_rl import KevPolicyWrapper, compute_exact_expected_rl_loss

    logits = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    all_rewards = torch.tensor([1.0, -1.0, -5.0])
    ref_probs = torch.tensor([0.5, 0.25, 0.25])

    loss, stats = compute_exact_expected_rl_loss(logits, all_rewards, ref_probs=ref_probs, beta=0.05)
    loss.backward()
    assert not stats["zero_var"]
    assert stats["kl"] > 0.0
    assert "expected_reward" in stats
    assert logits.grad[0].item() < 0.0 < logits.grad[2].item()

    # Zero-variance + beta=0 + entropy_coef=0 must still keep grad graph and allow backward().
    logits_zv = torch.tensor([0.2, -0.2], requires_grad=True)
    loss_zv, stats_zv = compute_exact_expected_rl_loss(
        logits_zv, torch.tensor([0.5, 0.5]), ref_probs=None, beta=0.0, entropy_coef=0.0
    )
    assert stats_zv["zero_var"] is True
    assert loss_zv.requires_grad
    loss_zv.backward()
    assert torch.allclose(logits_zv.grad, torch.zeros_like(logits_zv))

    # Verify length-sorted batched scoring preserves original order
    class DummyModel:
        def eval(self): pass
        def parameters(self): return iter([torch.zeros(1)])
        def encode(self, tok, rec, **kw):
            return {"ids": list(range(len(rec["state"]))), "k": len(rec["questions"][0]["options"])}
        def forward_batch(self, encs):
            return [[torch.arange(e["k"], dtype=torch.float32)] for e in encs]

    policy = KevPolicyWrapper(tok=None, model=DummyModel())
    b1 = chess.Board()
    b2 = chess.Board()
    b2.push_san("e4")
    chosen = policy.select_moves_batch([b1, b2], [[], ["e4"]], arm="fen_pgn", llm_colors=[True, False], greedy=True)
    assert len(chosen) == 2
    assert chosen[0][0] in b1.legal_moves
    assert chosen[1][0] in b2.legal_moves

    # Verify cosine LR schedule decays smoothly from 1.0 to min_lr_ratio across stage
    from chess_rl.kev_rl import _cosine_lr_multiplier
    assert _cosine_lr_multiplier(256, 256, 512, 0.1) == pytest.approx(1.0)
    assert _cosine_lr_multiplier(384, 256, 512, 0.1) == pytest.approx(0.55)
    assert _cosine_lr_multiplier(512, 256, 512, 0.1) == pytest.approx(0.1)
    assert _cosine_lr_multiplier(600, 256, 512, 0.1) == pytest.approx(0.1)


def test_setup_gpu_env_constraints_and_torchcodec(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import setup_gpu_env as sge

    assert sge.strip_local_version("2.10.0+cu128") == "2.10.0"
    assert sge.torchcodec_spec_for_torch("2.8.0+cu128") == "torchcodec==0.7.*"
    assert sge.torchcodec_spec_for_torch("2.10.0+cu128") == "torchcodec==0.10.*"
    assert sge.torchcodec_spec_for_torch("2.11.0+cu128") == "torchcodec>=0.11.0,<0.12.0"

    cfile = tmp_path / "constraints.txt"
    pinned = sge.write_host_constraints(cfile, packages=("pytest", "nonexistent_pkg_xyz"))
    assert "pytest" in pinned and "nonexistent_pkg_xyz" not in pinned
    assert f"pytest=={pinned['pytest']}" in cfile.read_text(encoding="utf-8")


# --- live stockfish (skipped unless binary present) ---

_sf_missing = not (
    os.path.exists("stockfish/stockfish.exe")
    or os.path.exists("stockfish/stockfish")
)


@pytest.mark.stockfish
@pytest.mark.skipif(_sf_missing, reason="stockfish binary not found")
def test_live_reward_strategic_e4_better_than_a4():
    m = StockfishManager(threads=1, hash_mb=32, num_workers=4)
    try:
        analyst = m.get_analyst()
        r_e4 = reward_strategic("<think>t</think><move>e4</move>", chess.Board(), analyst, nodes=20000)
        r_a4 = reward_strategic("<think>t</think><move>a4</move>", chess.Board(), analyst, nodes=20000)
        assert r_e4 is not None and r_a4 is not None
        assert r_e4 > r_a4

        # Verify parallel MultiPV batch scoring & parallel opponent play_batch
        b1 = chess.Board()
        b2 = chess.Board()
        b2.push_san("e4")
        cache = PositionAnalysisCache()
        mpv = m.score_all_moves_batch([b1.fen(), b2.fen()], cache=cache, nodes=30000)
        assert len(mpv[b1.fen()]) == len(list(b1.legal_moves))
        assert len(mpv[b2.fen()]) == len(list(b2.legal_moves))
        assert mpv[b1.fen()]["e2e4"] > mpv[b1.fen()]["a2a4"]

        moves = m.play_batch([b1, b2], nodes=5000)
        assert len(moves) == 2 and moves[0] in b1.legal_moves and moves[1] in b2.legal_moves

        pair_res = m.score_moves_batch([(b1.fen(), "e2e4"), (b1.fen(), "a2a4")], cache=PositionAnalysisCache(), nodes=20000)
        assert pair_res[(b1.fen(), "e2e4")] > pair_res[(b1.fen(), "a2a4")]
    finally:
        m.close()
