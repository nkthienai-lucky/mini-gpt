from pathlib import Path

import pytest
import torch

from checkpoint import load_checkpoint, save_checkpoint
from config import Config
from data import CharTokenizer, TextDataset, get_batch
from model import MiniGPT
import train
from train import estimate_loss, train_model


def tiny_config(**overrides) -> Config:
    values = {
        "seed": 7,
        "block_size": 4,
        "n_layer": 1,
        "n_head": 1,
        "n_embd": 8,
        "dropout": 0.0,
        "batch_size": 4,
        "learning_rate": 0.05,
        "max_steps": 10,
        "eval_interval": 5,
        "eval_iters": 2,
        "warmup_steps": 0,
        "device": "cpu",
    }
    values.update(overrides)
    return Config(**values)


def test_tiny_training_run_reduces_loss(tmp_path: Path):
    data_path = tmp_path / "input.txt"
    data_path.write_text("abcd" * 40, encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"

    metrics = train_model(tiny_config(max_steps=20), data_path, checkpoint_path)

    assert checkpoint_path.exists()
    assert metrics["train_loss"][-1] < metrics["train_loss"][0]


def test_training_saves_latest_and_best_checkpoints(tmp_path: Path):
    data_path = tmp_path / "input.txt"
    data_path.write_text("abcd" * 40, encoding="utf-8")
    checkpoint_path = tmp_path / "run.pt"

    train_model(tiny_config(max_steps=10, eval_interval=5), data_path, checkpoint_path)

    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()
    _, _, latest = load_checkpoint(tmp_path / "latest.pt", torch.device("cpu"))
    _, _, best = load_checkpoint(tmp_path / "best.pt", torch.device("cpu"))
    assert latest["step"] == 10
    assert best["metrics"]["best_step"] in {0.0, 5.0, 10.0}
    assert best["metrics"]["best_val_loss"] == min(best["metrics"]["val_loss"])


def test_estimate_loss_returns_finite_train_and_validation_values():
    tokenizer = CharTokenizer.from_text("abcd" * 20)
    tokens = tokenizer.encode("abcd" * 20)
    dataset = TextDataset(tokenizer, tokens[:60], tokens[60:])
    config = tiny_config(eval_iters=2)
    model = MiniGPT(tokenizer.vocab_size, config)

    losses = estimate_loss(model, dataset, config)

    assert set(losses) == {"train", "val"}
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())


def test_checkpoint_round_trip_restores_logits_and_metadata(tmp_path: Path):
    config = tiny_config()
    tokenizer = CharTokenizer.from_text("abcd" * 20)
    model = MiniGPT(tokenizer.vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    path = tmp_path / "checkpoint.pt"
    idx = torch.tensor([[0, 1, 2, 3]])

    with torch.no_grad():
        expected_logits, _, _ = model(idx)
    save_checkpoint(path, model, optimizer, config, tokenizer, step=12, metrics={"train_loss": [1.0]})

    restored, restored_tokenizer, metadata = load_checkpoint(path, torch.device("cpu"))
    with torch.no_grad():
        actual_logits, _, _ = restored(idx)

    assert torch.equal(actual_logits, expected_logits)
    assert restored.config == config
    assert restored_tokenizer.stoi == tokenizer.stoi
    assert metadata["step"] == 12


def test_checkpoint_loads_with_explicit_cpu_map_location(tmp_path: Path):
    config = tiny_config()
    tokenizer = CharTokenizer.from_text("abcd" * 20)
    model = MiniGPT(tokenizer.vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(path, model, optimizer, config, tokenizer, step=0, metrics={})
    restored, _, _ = load_checkpoint(path, torch.device("cpu"))

    assert next(restored.parameters()).device == torch.device("cpu")


def test_final_evaluation_reflects_saved_weights(tmp_path: Path, monkeypatch):
    data_path = tmp_path / "input.txt"
    data_path.write_text("abcd" * 40, encoding="utf-8")
    checkpoint_path = tmp_path / "run.pt"
    evaluated_states = []

    def recording_estimate_loss(model, dataset, config):
        evaluated_states.append(
            {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        )
        return estimate_loss(model, dataset, config)

    monkeypatch.setattr(train, "estimate_loss", recording_estimate_loss)
    metrics = train_model(
        tiny_config(max_steps=10, eval_interval=5), data_path, checkpoint_path
    )

    # Evaluations run after 0, 5 and 10 optimizer updates: the last one sees
    # exactly the weights written to the final checkpoint.
    assert metrics["steps"] == [0.0, 5.0, 10.0]
    payload = torch.load(checkpoint_path, weights_only=True)
    assert payload["step"] == 10
    saved = payload["model_state_dict"]
    assert all(torch.equal(evaluated_states[-1][name], saved[name]) for name in saved)
    assert not all(
        torch.equal(evaluated_states[-2][name], saved[name]) for name in saved
    )


def test_final_eval_is_not_duplicated_when_max_steps_hits_interval(tmp_path: Path):
    data_path = tmp_path / "input.txt"
    data_path.write_text("abcd" * 40, encoding="utf-8")

    metrics = train_model(
        tiny_config(max_steps=7, eval_interval=5), data_path, tmp_path / "run.pt"
    )

    assert metrics["steps"] == [0.0, 5.0, 7.0]


def test_load_checkpoint_rejects_vocab_size_mismatch(tmp_path: Path):
    config = tiny_config()
    tokenizer = CharTokenizer.from_text("abcd" * 20)
    model = MiniGPT(tokenizer.vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, config, tokenizer, step=0, metrics={})

    payload = torch.load(path, weights_only=True)
    payload["tokenizer"]["stoi"] = {"a": 0, "b": 1, "c": 2}
    torch.save(payload, path)

    with pytest.raises(ValueError, match=r"vocab_size 4 does not match .* has 3 characters"):
        load_checkpoint(path, torch.device("cpu"))
