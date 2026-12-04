"""Offline tests for the Colab staging helpers in ``notebooks/colab_setup.py``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[2] / "notebooks" / "colab_setup.py"


def _load_colab_setup() -> ModuleType:
    spec = importlib.util.spec_from_file_location("colab_setup", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


colab_setup = _load_colab_setup()


def _make_dataset(root: Path, name: str, n_files: int) -> Path:
    ds = root / name / "bottle" / "train" / "good"
    ds.mkdir(parents=True)
    for i in range(n_files):
        (ds / f"{i:03d}.png").write_bytes(b"x")
    return root / name


def test_stage_data_locally_copies_once_and_writes_marker(tmp_path: Path) -> None:
    drive = tmp_path / "drive" / "data"
    local = tmp_path / "repo" / "data"
    _make_dataset(drive, "mvtec_ad", 3)

    colab_setup.stage_data_locally(("mvtec_ad",), drive_data=drive, local_data=local)

    assert sorted(p.name for p in (local / "mvtec_ad/bottle/train/good").iterdir()) == [
        "000.png",
        "001.png",
        "002.png",
    ]
    assert (local / ".mvtec_ad.staged").read_text().strip() == "3"

    # A second call must not copy again (new Drive file stays absent locally).
    (drive / "mvtec_ad/bottle/train/good/999.png").write_bytes(b"x")
    colab_setup.stage_data_locally(("mvtec_ad",), drive_data=drive, local_data=local)
    assert not (local / "mvtec_ad/bottle/train/good/999.png").exists()


def test_stage_data_locally_redoes_interrupted_copy(tmp_path: Path) -> None:
    drive = tmp_path / "drive" / "data"
    local = tmp_path / "repo" / "data"
    _make_dataset(drive, "visa", 2)
    stale = local / "visa" / "stale.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"partial")  # no marker: the earlier copy never finished

    colab_setup.stage_data_locally(("visa",), drive_data=drive, local_data=local)

    assert not stale.exists()
    assert (local / ".visa.staged").read_text().strip() == "2"


def test_stage_data_locally_replaces_drive_symlink_without_touching_drive(
    tmp_path: Path,
) -> None:
    drive = tmp_path / "drive" / "data"
    _make_dataset(drive, "imagenette", 1)
    repo = tmp_path / "repo"
    repo.mkdir()
    local = repo / "data"
    local.symlink_to(drive)  # how the older setup linked data/ into Drive

    colab_setup.stage_data_locally(("imagenette",), drive_data=drive, local_data=local)

    assert local.is_dir() and not local.is_symlink()
    assert (drive / "imagenette/bottle/train/good/000.png").is_file()
    assert not (drive / ".imagenette.staged").exists()


def test_stage_data_locally_missing_dataset_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="COLAB_SPRINT3_RUNBOOK"):
        colab_setup.stage_data_locally(
            ("mvtec_ad",), drive_data=tmp_path / "drive", local_data=tmp_path / "local"
        )


def test_persist_weight_caches_moves_existing_files_and_links(tmp_path: Path) -> None:
    home = tmp_path / "home"
    existing = home / ".cache" / "clip" / "weights.bin"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"w")
    drive_root = tmp_path / "drive"

    colab_setup.persist_weight_caches(drive_root=drive_root, home=home)

    for name in ("clip", "anomalib"):
        link = home / ".cache" / name
        assert link.is_symlink()
        assert link.resolve() == (drive_root / ".cache" / name).resolve()
    assert (drive_root / ".cache/clip/weights.bin").read_bytes() == b"w"

    colab_setup.persist_weight_caches(drive_root=drive_root, home=home)  # idempotent


def test_run_logged_streams_to_log_and_raises_on_failure(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "run.log"

    colab_setup.run_logged([sys.executable, "-c", "print('hello')"], log_path, cwd=tmp_path)
    assert "hello" in log_path.read_text()

    with pytest.raises(subprocess.CalledProcessError):
        colab_setup.run_logged(
            [sys.executable, "-c", "raise SystemExit(3)"], log_path, cwd=tmp_path
        )
