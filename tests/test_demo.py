"""Tests for the demo (src/demo.py and app.py). Stockfish tests are skipped if it is not installed;
models: a tiny random T5 on the CPU only."""

import json
import shutil

import chess
import pytest

import src.demo
from src.demo import (EXAMPLES, InputError, check_comment, claim_colour, comment_move, demo_device, engine_best_move,
                      demo_generation, highlight_spans, is_hub_id, legal_moves_san, load_commenter, parse_move,
                      parse_position)
from src.utils import REPO_ROOT, load_config

CONFIG = load_config()
needs_stockfish = pytest.mark.skipif(shutil.which(CONFIG["engine"]["path"]) is None, reason="Stockfish not installed")


@pytest.fixture(autouse=True)
def template_by_default(monkeypatch):
    """App tests use the template baseline unless a test sets DEMO_CHECKPOINT: no local model,
    no download of demo.hub_model_id."""
    monkeypatch.setenv("DEMO_CHECKPOINT", "template")


@pytest.fixture(scope="module")
def engine():
    from src.demo import open_engine

    if shutil.which(CONFIG["engine"]["path"]) is None:
        pytest.skip("Stockfish not installed")
    process = open_engine(CONFIG["engine"])
    yield process
    process.quit()


def test_invalid_positions_give_clear_errors():
    with pytest.raises(InputError, match="Enter a position"):
        parse_position("  ")
    with pytest.raises(InputError, match="Invalid FEN"):
        parse_position("not a fen")
    with pytest.raises(InputError, match="Impossible position"):
        parse_position("8/8/8/8/8/8/8/8 w - - 0 1")  # no kings
    with pytest.raises(InputError, match="already over"):
        parse_position("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")  # fool's mate
    assert parse_position("  rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR   w KQkq - 0 1 ") == chess.Board()


def test_invalid_moves_give_clear_errors():
    board = chess.Board()
    assert parse_move(board, " Nf3 ") == chess.Move.from_uci("g1f3")
    with pytest.raises(InputError, match="not legal here \\(White to move\\). Legal moves: .*Nf3"):
        parse_move(board, "Nf6")
    with pytest.raises(InputError, match="not a move in SAN"):
        parse_move(board, "hello")
    with pytest.raises(InputError, match="Enter a move"):
        parse_move(board, "")
    two_knights = chess.Board("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1")
    with pytest.raises(InputError, match="ambiguous"):
        parse_move(two_knights, "Nd2")


def test_mac_gpu_is_refused(monkeypatch):
    monkeypatch.setenv("DEMO_DEVICE", "mps")
    with pytest.raises(RuntimeError, match="refused"):
        demo_device()
    monkeypatch.setenv("DEMO_DEVICE", "cpu")
    assert demo_device() == "cpu"


def test_examples_with_the_template(engine):
    commenter = load_commenter(None, CONFIG)
    assert commenter.name == "template" and commenter.model is None
    expected = {"Qxf7#": ("mate", "true"), "Nc7+": ("fork", "true"), "Bg4": ("pin", "true"), "Qg4": ("material", "true")}
    for _, fen, san in EXAMPLES:
        result = comment_move(fen, san, commenter, engine, CONFIG)
        assert result.comment and result.row["move_san"] == san
        assert "concepts: none" in result.source
        claims = {(c["kind"], c["verdict"]) for c in result.claims}
        if san in expected:
            assert expected[san] in claims
        assert all(c["verdict"] == "true" for c in result.claims)  # the template states only true facts
    with pytest.raises(InputError):
        comment_move(EXAMPLES[0][1], "Ke2??", commenter, engine, CONFIG)


def test_checker_groups_claims_as_in_the_metric(engine):
    _, fen, san = EXAMPLES[2]  # 2.Qg4?? hangs the queen
    row = comment_move(fen, san, load_commenter(None, CONFIG), engine, CONFIG).row
    claims = {c["kind"]: c for c in check_comment("A brilliant move! It wins material.", row, CONFIG["engine"]["thresholds"])}
    assert claims["move_quality"]["verdict"] == "false" and claims["move_quality"]["reported as"] == "main metric"
    assert claims["material"]["reported as"] == "counted only if verified true"


def tiny_checkpoint(folder):
    """A tiny random T5 run folder (best/ + the run's config.json), for CPU tests."""
    import torch
    from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small", local_files_only=True)
    model = T5ForConditionalGeneration(T5Config(vocab_size=len(tokenizer), d_model=16, d_kv=4, d_ff=32, num_layers=1,
                                                num_heads=2, decoder_start_token_id=0, pad_token_id=0))
    best = folder / "tiny_run" / "best"
    model.save_pretrained(best)
    tokenizer.save_pretrained(best)
    run_cfg = {**CONFIG["training"], "inputs": {"engine_features": False, "concepts": True},
               "generation": {"num_beams": 1, "max_new_tokens": 4}}
    (best.parent / "config.json").write_text(json.dumps(run_cfg))
    return best


def test_checkpoint_folder_loads_on_cpu_and_comments(engine, tmp_path):
    best = tiny_checkpoint(tmp_path)
    commenter = load_commenter(best, {**CONFIG, "demo": {**CONFIG["demo"], "decoding": None},
                                      "training": {**CONFIG["training"],
                                                   "generation": {"num_beams": 1, "max_new_tokens": 4}}})
    assert commenter.name == "tiny_run" and commenter.device == "cpu" and "M parameters" in commenter.size
    assert next(commenter.model.parameters()).device.type == "cpu"
    result = comment_move(EXAMPLES[0][1], EXAMPLES[0][2], commenter, engine, CONFIG)
    assert isinstance(result.comment, str) and "engine:" not in result.source  # the run's own inputs
    with pytest.raises(InputError, match="not found"):
        load_commenter(tmp_path / "missing", CONFIG)
    with pytest.raises(InputError, match="No model weights"):
        load_commenter(tmp_path, CONFIG)


@needs_stockfish
def test_app_page_comments_an_example_and_reports_bad_input():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    app.selectbox(key="example").set_value(EXAMPLES[1][0]).run()
    assert app.text_input(key="fen").value == EXAMPLES[1][1]
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Checkmate" in m.value for m in app.markdown)
    app.text_input(key="san").set_value("Ke3").run()
    app.button[0].click().run()
    assert app.error and "not legal" in app.error[0].value


def test_move_list_best_move_and_claim_highlighting(engine):
    board = chess.Board()
    sans = legal_moves_san(board)
    assert len(sans) == 20 and sans[:4] == ["Na3", "Nc3", "Nf3", "Nh3"] and sans[-1] == "h4"  # pieces first
    _, fen, _ = EXAMPLES[1]
    assert engine_best_move(engine, chess.Board(fen), CONFIG["engine"]) == "Qxf7#"
    claims = [{"words": "blunder", "kind": "move_quality", "verdict": "false"},
              {"words": "wins material", "kind": "material", "verdict": "false"},
              {"words": "Nf3", "kind": "notation", "verdict": "true"}]
    pieces = highlight_spans("Blunder! It wins material, Nf3 next.", claims)
    assert "".join(text for text, _ in pieces) == "Blunder! It wins material, Nf3 next."
    assert [(text, claim_colour(c)) for text, c in pieces if c] == [("Blunder", "false"), ("wins material", "uncounted"),
                                                                     ("Nf3", "true")]
    assert highlight_spans("", claims) == [] and highlight_spans("No claim.", []) == [("No claim.", None)]


@needs_stockfish
def test_app_starts_with_a_commented_example_and_comments_a_chosen_move():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception and not app.error
    assert app.selectbox(key="example").value == EXAMPLES[2][0]  # preselected, already commented
    assert app.selectbox(key="move").value.startswith("Qg4")
    assert any("class='cc-card" in m.value and "Blunder" in m.value for m in app.markdown)
    best = next(o for o in app.selectbox(key="move").options if "★" in o)
    app.selectbox(key="move").set_value(best).run()  # choosing a move comments it, no typing
    assert not app.exception and not app.error
    assert any("class='cc-card" in m.value and "Best move" in m.value for m in app.markdown)
    app.text_input(key="fen").set_value("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1").run()  # own position: no move yet
    assert app.selectbox(key="example").value == "(your own position)"
    assert app.selectbox(key="move").value == "Choose a move ..." and not any("class='cc-card" in m.value for m in app.markdown)
    app.text_input(key="fen").set_value("not a fen").run()
    assert app.error and "Invalid FEN" in app.error[0].value


@needs_stockfish
def test_app_loads_the_default_checkpoint_and_compares_with_the_template(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_CHECKPOINT", str(tiny_checkpoint(tmp_path)))
    app = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception and app.text_input(key="checkpoint").value.endswith("best")
    assert any("tiny_run" in m.value and f"decoding: **{CONFIG['demo']['decoding']}**" in m.value
               for m in app.sidebar.success)
    app.toggle(key="compare").set_value(True).run()
    card = next(m.value for m in app.markdown if "class='cc-card" in m.value)
    assert "template baseline" in card and "tiny_run" in card and f"decoding {CONFIG['demo']['decoding']}" in card


def test_demo_decoding_comes_from_the_config():
    name, generation = demo_generation(CONFIG)
    assert generation == CONFIG["evaluation"]["decodings"][CONFIG["demo"]["decoding"]] and name == CONFIG["demo"]["decoding"]
    name, generation = demo_generation({**CONFIG, "demo": {"decoding": None}})
    assert generation == CONFIG["training"]["generation"] and name == "greedy"
    with pytest.raises(SystemExit, match="not one of"):
        demo_generation({**CONFIG, "demo": {"decoding": "beam99"}})


def test_hub_model_ids_are_told_apart_from_local_paths(tmp_path):
    assert is_hub_id("chMoGia/chess-commentary-flan-t5-base")
    assert not is_hub_id("models/flan-t5-base_lr3e-05/best") and not is_hub_id("./a/b") and not is_hub_id("a/")
    (tmp_path / "user").mkdir()
    (tmp_path / "user" / "repo").mkdir()
    assert not is_hub_id(str(tmp_path / "user" / "repo"))


def test_hub_model_id_loads_the_downloaded_checkpoint(tmp_path, monkeypatch):
    best = tiny_checkpoint(tmp_path)
    (best.parent / "config.json").unlink()  # the Hub repo holds only best/: settings from the config
    monkeypatch.setattr(src.demo, "hub_folder", lambda repo_id: best)
    commenter = load_commenter("user/tiny-model", CONFIG)
    assert commenter.name == "user/tiny-model" and commenter.decoding == CONFIG["demo"]["decoding"]
    assert commenter.settings["inputs"] == CONFIG["training"]["inputs"]


def test_config_has_a_hub_fallback_for_the_space():
    assert is_hub_id(CONFIG["demo"]["hub_model_id"])


def test_stockfish_path_falls_back_to_debian_location(monkeypatch, tmp_path):
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    fake = tmp_path / "stockfish"
    fake.write_text("")
    monkeypatch.setattr(src.demo, "DEBIAN_STOCKFISH", str(fake))
    assert src.demo.stockfish_path({"path": "no-such-engine-xyz"}) == str(fake)  # not on PATH: apt's location
    monkeypatch.setenv("STOCKFISH_PATH", "/opt/sf")
    assert src.demo.stockfish_path({"path": "no-such-engine-xyz"}) == "/opt/sf"


def test_requirements_torch_lines_are_skipped_by_notebook_and_docker_filters():
    import re

    lines = [line for line in (REPO_ROOT / "requirements.txt").read_text().splitlines() if line.startswith("torch")]
    assert len(lines) == 2 and any("%2Bcpu" in line for line in lines)  # CPU wheel for the hosted demo
    assert all(re.match(r"^torch( @|==)", line) for line in lines)  # what the notebooks and Dockerfiles drop
    for path in ["notebooks/kaggle_train.ipynb", "notebooks/train_colab.ipynb", "notebooks/train_qwen_colab.ipynb"]:
        assert '^torch( @|==)' in (REPO_ROOT / path).read_text()
    assert (REPO_ROOT / "packages.txt").read_text().split() == ["stockfish"]


@needs_stockfish
def test_sidebar_shows_the_engine_uci_name(engine):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120).run()
    assert app.text_input(key="checkpoint").label == "Checkpoint (local folder or Hugging Face id)"
    caption = next(c.value for c in app.sidebar.caption if c.value.startswith("Models run on the CPU."))
    assert engine.id["name"] in caption  # from the engine's UCI "id name", e.g. "Stockfish 17"
