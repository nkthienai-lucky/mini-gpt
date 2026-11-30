"""Tests for the Hub checkpoint download helpers (torch-free)."""

from pathlib import Path

import hub
import webapp


def test_ensure_checkpoint_passes_revision_env(tmp_path, monkeypatch):
    local = tmp_path / "shakespeare.pt"
    downloaded = tmp_path / "hub" / "shakespeare.pt"
    downloaded.parent.mkdir()
    downloaded.write_bytes(b"checkpoint")
    seen = {}

    def fake_download(repo_id, filename, local_dir, revision=None):
        seen["revision"] = revision
        return downloaded

    monkeypatch.setattr("hub.hf_hub_download", fake_download)
    monkeypatch.setenv("MINIGPT_CHECKPOINT_REVISION", "abc123")
    hub.ensure_checkpoint(local)
    assert seen["revision"] == "abc123"


def test_ensure_checkpoint_pins_hub_revision_by_default(tmp_path, monkeypatch):
    local = tmp_path / "shakespeare.pt"
    downloaded = tmp_path / "hub" / "shakespeare.pt"
    downloaded.parent.mkdir()
    downloaded.write_bytes(b"checkpoint")
    seen = {}

    def fake_download(repo_id, filename, local_dir, revision=None):
        seen["revision"] = revision
        return downloaded

    monkeypatch.setattr("hub.hf_hub_download", fake_download)
    monkeypatch.delenv("MINIGPT_CHECKPOINT_REVISION", raising=False)
    hub.ensure_checkpoint(local)
    assert seen["revision"] == hub.HF_REVISION
    assert len(hub.HF_REVISION) == 40 and int(hub.HF_REVISION, 16) >= 0

    seen.clear()
    monkeypatch.setenv("MINIGPT_CHECKPOINT_REVISION", "")
    hub.ensure_checkpoint(local)
    assert seen["revision"] == hub.HF_REVISION


def test_render_yaml_pins_the_same_revision_as_the_code():
    text = (Path(__file__).resolve().parents[1] / "render.yaml").read_text()
    assert "MINIGPT_CHECKPOINT_REVISION" in text
    assert hub.HF_REVISION in text


def test_resolve_checkpoint_prefers_environment_override(tmp_path, monkeypatch):
    override = tmp_path / "custom.pt"
    override.write_bytes(b"placeholder")
    monkeypatch.setenv("MINIGPT_CHECKPOINT", str(override))

    assert hub.resolve_checkpoint() == override


def test_resolve_checkpoint_falls_back_to_repo_checkpoint(monkeypatch):
    monkeypatch.delenv("MINIGPT_CHECKPOINT", raising=False)

    resolved = hub.resolve_checkpoint()

    # The checkpoint is gitignored, so only the resolved name is checked.
    assert resolved.name == "shakespeare.pt"


def test_ensure_checkpoint_returns_existing_file_without_download(tmp_path, monkeypatch):
    local = tmp_path / "shakespeare.pt"
    local.write_bytes(b"checkpoint")

    def boom(*args, **kwargs):
        raise AssertionError("must not download when the file exists")

    monkeypatch.setattr("hub.hf_hub_download", boom)

    assert hub.ensure_checkpoint(local) == local


def test_ensure_checkpoint_downloads_missing_file_from_hub(tmp_path, monkeypatch):
    local = tmp_path / "shakespeare.pt"
    downloaded = tmp_path / "hub" / "shakespeare.pt"
    downloaded.parent.mkdir()
    downloaded.write_bytes(b"checkpoint")
    monkeypatch.delenv("MINIGPT_CHECKPOINT", raising=False)

    def fake_download(repo_id, filename, local_dir, revision=None):
        assert repo_id == "Thienpkae/mini-gpt-shakespeare"
        assert filename == "shakespeare.pt"
        return downloaded

    monkeypatch.setattr("hub.hf_hub_download", fake_download)
    monkeypatch.setattr("hub.DEFAULT_CHECKPOINT", local)

    assert hub.ensure_checkpoint(local) == downloaded


def test_webapp_reexports_hub():
    # Render's build command and notebooks/attention_explained.ipynb import
    # these names from webapp.
    assert webapp.ensure_checkpoint is hub.ensure_checkpoint
    assert webapp.resolve_checkpoint is hub.resolve_checkpoint
    assert webapp.HF_REVISION == hub.HF_REVISION


def test_importing_webapp_and_hub_does_not_import_torch():
    import subprocess
    import sys

    code = (
        "import sys, webapp, hub; "
        "assert 'torch' not in sys.modules and 'huggingface_hub' not in sys.modules"
    )
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root)
