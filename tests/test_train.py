"""Tests for the model inputs and the training script (tiny random T5, no download)."""

import math

import numpy as np
import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from src.inputs import build_source
from src.train import batch_loss, epoch_order, resume_folder, save_checkpoint

# 1.e4 e5 2.Nf3, a good move; the engine's reply is 2...Nc6.
ROW = {
    "previous_fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "move_san": "Nf3",
    "move_uci": "g1f3", "moved_piece": "knight", "captured_piece": float("nan"), "is_castling": False,
    "is_promotion": False, "is_checkmate": False, "gives_check": False, "move_class": "best", "cp_loss": 0,
    "eval_before": 30, "eval_after": 32, "best_move_san": "Nf3", "reply_uci": "b8c6", "mate_after": float("nan"),
    "pieces_won_line": np.array([]), "pieces_lost_line": np.array([]), "fork_targets": np.array([]),
    "pins_by_mover_after": 0, "concepts": np.array(["development"]),
}


def tiny_t5() -> T5ForConditionalGeneration:
    torch.manual_seed(0)
    config = T5Config(vocab_size=100, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2,
                      decoder_start_token_id=0, pad_token_id=0)
    return T5ForConditionalGeneration(config)


def test_build_source_fields_and_ablations():
    full = build_source(ROW)
    assert "move: 2. Nf3 (white knight)" in full
    assert "engine: best, loss 0 cp, eval 30 -> 32 for the mover, best Nf3, reply Nc6" in full
    assert full.endswith("concepts: development")
    no_engine = build_source(ROW, engine_features=False)
    assert "engine:" not in no_engine and "concepts: development" in no_engine
    assert "concepts" not in build_source(ROW, concepts=False)


def test_build_source_black_move_capture_and_mate():
    row = {**ROW, "previous_fen": ROW["previous_fen"].replace(" w ", " b "), "move_san": "Qxf2#",
           "captured_piece": "pawn", "is_checkmate": True, "gives_check": True, "mate_after": 0,
           "reply_uci": float("nan"), "concepts": np.array([])}
    text = build_source(row)
    assert "move: 2... Qxf2# (black knight, takes pawn, checkmate)" in text
    assert "reply" not in text and "concepts: none" in text


def test_forward_pass_loss_ignores_padding_and_backpropagates():
    model = tiny_t5()
    batch = {"input_ids": torch.tensor([[5, 6, 7, 1], [8, 9, 1, 0]]),
             "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
             "labels": torch.tensor([[10, 11, 1], [12, 1, -100]])}
    loss = batch_loss(model, batch, torch.device("cpu"), None)
    assert math.isfinite(loss.item()) and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_epoch_order_depends_only_on_seed_and_epoch():
    assert (epoch_order(100, 1, 42) == epoch_order(100, 1, 42)).all()
    assert not (epoch_order(100, 1, 42) == epoch_order(100, 2, 42)).all()
    assert sorted(epoch_order(100, 3, 42)) == list(range(100))


class FakeTokenizer:
    """Stands in for a tokenizer: save_checkpoint only calls save_pretrained."""

    def save_pretrained(self, path):
        (path / "tokenizer.json").write_text("{}")


def test_save_checkpoint_replaces_the_previous_one(tmp_path):
    model, path = tiny_t5(), tmp_path / "run" / "last"
    path.parent.mkdir()
    save_checkpoint(path, model, FakeTokenizer(), {"step": 1})
    save_checkpoint(path, model, FakeTokenizer(), {"step": 2})
    assert torch.load(path / "state.pt")["step"] == 2
    assert sorted(p.name for p in path.parent.iterdir()) == ["last"]  # no .tmp / .old left
    assert resume_folder(path.parent) == path
    assert resume_folder(tmp_path) is None


def test_sweep_table_lists_finished_and_running_runs(tmp_path):
    import json

    from src.sweep import sweep_table

    done, running = tmp_path / "t5_lr0.0001", tmp_path / "t5_lr0.0003"
    for run, lr in ((done, 1e-4), (running, 3e-4)):
        run.mkdir()
        (run / "config.json").write_text(json.dumps({"learning_rate": lr}))
        (run / "log.jsonl").write_text(json.dumps({"step": 1000, "val_loss": 2.5}) + "\n")
    (done / "done.json").write_text("{}")
    (done / "val_metrics.json").write_text(json.dumps(
        {"model": {"chrf": 20.0, "claim_precision": 0.5}, "human": {"claim_precision": 0.65}}))
    table = sweep_table(tmp_path)
    assert "| t5_lr0.0001 | 0.0001 | 2.5000 | 1,000 | 20.0 | - | - | 50.0 |" in table
    assert "| t5_lr0.0003 | 0.0003 | 2.5000 | 1,000 | running (step 1,000) |" in table
    assert "| human comments |  |  |  | - | - | - | 65.0 |" in table


def test_rescore_recomputes_val_metrics_from_the_saved_sample(tmp_path):
    import json

    import pandas as pd

    from src.sweep import rescore_runs
    from src.utils import load_config

    keys = {"game_id": ["g1", "g2"], "move_number": [3, 3], "mover": ["white", "white"]}
    base = {**ROW, "is_best": True, "mate_before": float("nan"), "material_before": 0, "material_after_move": 0,
            "material_after_line": 0, "pv_after": np.array(["b8c6"]), "pins_before": 0, "pins_after": 0}
    val_rows = pd.DataFrame([{**base, "comment": "Develops the knight."}, {**base, "comment": "A blunder."}]).assign(**keys)
    run, unfinished = tmp_path / "t5_lr0.0001", tmp_path / "t5_lr0.0003"
    run.mkdir(), unfinished.mkdir()
    sample = pd.DataFrame(keys).assign(source="x", reference=val_rows["comment"],
                                       prediction=["Nf3 is a blunder.", "move: 2. Nf3 (white knight) | engine: best"])
    sample.to_csv(run / "val_sample.csv", index=False)
    sample.to_csv(unfinished / "val_sample.csv", index=False)
    (run / "done.json").write_text("{}")
    (run / "val_metrics.json").write_text(json.dumps({"generation": {"num_beams": 1}, "model": {"chrf": 1.0}}))

    assert rescore_runs(tmp_path, load_config(), val_rows=val_rows) == ["t5_lr0.0001"]
    new = json.loads((run / "val_metrics.json").read_text())
    assert json.loads((run / "val_metrics.orig.json").read_text())["model"] == {"chrf": 1.0}  # original kept
    assert new["rescored"] and new["n_rows"] == 2 and new["generation"] == {"num_beams": 1}
    assert new["model"]["copy_rate"] == 0.5          # the second prediction copies the input text
    # model: "blunder" false (the engine's best move), "Nf3" right twice; human: "A blunder." false
    assert new["model"]["claim_precision"] == 2 / 3 and new["human"]["claim_precision"] == 0.0
    assert new["human"]["copy_rate"] == 0.0 and "chrf" not in new["human"]
    rescore_runs(tmp_path, load_config(), val_rows=val_rows)  # a second rescore keeps the first backup
    assert json.loads((run / "val_metrics.orig.json").read_text())["model"] == {"chrf": 1.0}
    with pytest.raises(ValueError):
        rescore_runs(tmp_path, load_config(), val_rows=val_rows.iloc[:1])  # a sample row missing from val


def test_each_ablation_changes_one_factor_of_the_full_model():
    from src.train import ablation_config
    from src.utils import load_config

    config = load_config()
    training, ablations = config["training"], config["ablations"]
    full = ablation_config(training, ablations, "full")
    budget = {"learning_rate": 3e-5, "epochs": 1, "run_name": "base-1ep-15k_full", "grad_accum_steps": 2,
              "data": {**training["data"], "subset_rows": 15000}}  # 2 x 8 rows: the effective batch stays 16
    assert full["batch_size"] == training["batch_size"] == 16
    assert {k for k in full if full[k] != training.get(k)} == set(budget)
    assert all(full[k] == v for k, v in budget.items()) and full["model"] == "google/flan-t5-base"
    expected = {"no_engine": {"inputs": {"engine_features": False, "concepts": True}},
                "no_concepts": {"inputs": {"engine_features": True, "concepts": False}},
                "raw_data": {"data": {**full["data"], "clean": False}},  # keeps the subset
                "full_lr1e-4": {"learning_rate": 1e-4}}
    assert set(ablations["runs"]) == {"full", *expected}
    for name, change in expected.items():
        cfg = ablation_config(training, ablations, name)
        assert cfg["run_name"] == f"base-1ep-15k_{name}"
        assert {k: cfg[k] for k in cfg if cfg[k] != full.get(k) and k != "run_name"} == change
    assert training["data"]["clean"] and training["data"]["subset_rows"] is None  # the base config is not modified


def test_subset_games_reach_the_row_count_with_whole_games():
    import pandas as pd

    from src.train import subset_games

    rows = pd.DataFrame({"game_id": [f"g{i}" for i in range(50) for _ in range(i % 5 + 1)]})  # 1-5 rows per game
    games = subset_games(rows, 40, seed=42)
    n = rows["game_id"].isin(games).sum()
    assert 40 <= n < 45  # whole games, stops at the first game that reaches the count
    assert games == subset_games(rows.sample(frac=1, random_state=0), 40, seed=42)  # row order does not matter
    assert games != subset_games(rows, 40, seed=43)


def test_ablations_need_the_learning_rate_and_a_known_name():
    from src.train import ablation_config
    from src.utils import load_config

    config = load_config()
    with pytest.raises(SystemExit, match="learning_rate"):
        ablation_config(config["training"], {**config["ablations"], "learning_rate": None}, "full")
    with pytest.raises(SystemExit, match="unknown ablation"):
        ablation_config(config["training"], {**config["ablations"], "learning_rate": 1e-4}, "no_engin")


def test_accumulated_micro_batches_give_the_full_batch_gradient():
    """Ablation settings (2 micro-batches of 8, here of 2) give the same step as one batch."""
    from src.train import accumulate_gradients, micro_batches

    cfg = {"batch_size": 4, "grad_accum_steps": 2}
    assert micro_batches(cfg) == (2, 2) and micro_batches({"batch_size": 16}) == (16, 1)
    with pytest.raises(SystemExit, match="divide"):
        micro_batches({"batch_size": 16, "grad_accum_steps": 3})
    torch.manual_seed(0)
    ids = torch.randint(1, 100, (4, 7))
    labels = torch.randint(1, 100, (4, 5))
    labels[0, 2:] = -100  # targets of different lengths: the token weights matter
    labels[3, 4:] = -100
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
    halves = [{k: v[:2] for k, v in batch.items()}, {k: v[2:] for k, v in batch.items()}]
    results = []
    for parts in ([batch], halves):
        model = tiny_t5().eval()  # no dropout (gradients are still computed)
        loss = accumulate_gradients(model, parts, cfg, torch.device("cpu"), None, torch.amp.GradScaler("cpu", enabled=False))
        results.append((loss.item(), [p.grad.clone() for p in model.parameters()]))
    (full_loss, full), (acc_loss, acc) = results
    assert math.isclose(full_loss, acc_loss, rel_tol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-7, rtol=1e-5) for a, b in zip(full, acc))
