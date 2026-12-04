# %% [markdown]
# # AnomalyInspect — Colab / Kaggle Setup Template
#
# Run these cells at the start of a Google Colab or Kaggle GPU session.
# Matches `docs/02_TRD.md` section 9 and uses the pinned `requirements-research.txt`.

# %%
"""Colab and Kaggle environment setup helpers for AnomalyInspect."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive/Anomaly_inspect")
REPO_URL = "https://github.com/Hassan092-prog/Anomaly_inspect.git"
REPO_DIR = Path("/content/Anomaly_inspect")


def check_runtime() -> None:
    """Print Python version and GPU status."""
    print(f"Python: {sys.version}")
    subprocess.run(["nvidia-smi"], check=False)


def mount_drive_and_link_dirs(
    repo_dir: Path = REPO_DIR,
    drive_root: Path = DRIVE_ROOT,
    folders: tuple[str, ...] = ("data", "artifacts", "runs", "results"),
) -> None:
    """Mount Google Drive in Colab and symlink persistent workspace directories.

    Pass ``folders=("artifacts", "runs", "results")`` and call :func:`stage_data_locally`
    to read datasets from the VM's local disk instead of through the Drive mount.
    """
    if importlib.util.find_spec("google.colab") is None:
        print("Not running in Google Colab; skipping Drive mount.")
        return

    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount("/content/drive")
    for folder in folders:
        target = drive_root / folder
        target.mkdir(parents=True, exist_ok=True)
        link = repo_dir / folder
        if link.is_symlink():
            continue
        if link.exists():
            # Preserve tracked files (e.g. results/.gitkeep, results/results.csv) on first
            # link, then clear the directory. Use shutil.move rather than Path.replace:
            # the Drive mount is a separate filesystem, so os.replace raises EXDEV.
            for item in link.iterdir():
                dest = target / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))
            shutil.rmtree(link)
        link.symlink_to(target)
        print(f"Linked {link} -> {target}")


def _count_files(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file())


def stage_data_locally(
    names: tuple[str, ...],
    drive_data: Path = DRIVE_ROOT / "data",
    local_data: Path = REPO_DIR / "data",
) -> None:
    """Copy dataset folders from Drive onto the VM's local disk, once per VM.

    Reading thousands of images through the Drive FUSE mount leaves the GPU idle while it
    waits on I/O, and that idle time still spends compute units. Each folder is copied once;
    a ``.<name>.staged`` marker (written only after the copy finishes) makes reruns skip it,
    and an interrupted copy is discarded and redone. ``data/splits/`` is not copied: splits
    are regenerated deterministically (sorted IDs, fixed seeds) by the sweep script.
    """
    if local_data.is_symlink():
        # Left over from a session that linked data/ to Drive; unlinking leaves Drive untouched.
        local_data.unlink()
    local_data.mkdir(parents=True, exist_ok=True)

    for name in names:
        src = drive_data / name
        if not src.is_dir():
            raise FileNotFoundError(
                f"{src} is missing. Stage it per docs/COLAB_SPRINT3_RUNBOOK.md section 2."
            )
        dest = local_data / name
        marker = local_data / f".{name}.staged"
        if marker.is_file():
            print(f"{name}: already on local disk ({marker.read_text().strip()} files)")
            continue
        if dest.exists():
            shutil.rmtree(dest)  # partial copy from an interrupted earlier attempt
        start = time.perf_counter()
        shutil.copytree(src, dest)
        n_src, n_dest = _count_files(src), _count_files(dest)
        if n_src != n_dest:
            raise RuntimeError(f"{name}: copied {n_dest} files but Drive has {n_src}")
        marker.write_text(f"{n_dest}\n")
        print(f"{name}: copied {n_dest} files in {time.perf_counter() - start:.0f}s")


def persist_weight_caches(drive_root: Path = DRIVE_ROOT, home: Path | None = None) -> None:
    """Symlink the CLIP and Anomalib weight caches to Drive so each session skips downloads.

    OpenCLIP stores WinCLIP weights under ``~/.cache/clip`` and Anomalib 2.7.1 stores the
    EfficientAD teacher under ``~/.cache/anomalib/pre_trained``.
    """
    home = Path.home() if home is None else home
    for name in ("clip", "anomalib"):
        target = drive_root / ".cache" / name
        target.mkdir(parents=True, exist_ok=True)
        link = home / ".cache" / name
        if link.is_symlink():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists():
            for item in link.iterdir():
                dest = target / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))
            shutil.rmtree(link)
        link.symlink_to(target)
        print(f"Linked {link} -> {target}")


def run_logged(cmd: list[str], log_path: Path, cwd: Path = REPO_DIR) -> None:
    """Run ``cmd``, streaming its output to the cell and appending it to ``log_path``.

    Raises ``subprocess.CalledProcessError`` on a non-zero exit so "Run all" stops there.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)


def install_pinned_research_deps(repo_dir: Path = REPO_DIR) -> None:
    """Install pinned CUDA-compatible research dependencies into the runtime."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements-research.txt"],
        cwd=repo_dir,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", ".", "--no-deps"],
        cwd=repo_dir,
        check=True,
    )


def verify_anomalib_setup() -> None:
    """Verify PyTorch CUDA availability and expected Anomalib 2.7.1 model imports."""
    import anomalib
    import torch
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd, Patchcore, WinClip

    print(f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    print(f"anomalib={anomalib.__version__}")
    print("models=", Patchcore.__name__, EfficientAd.__name__, WinClip.__name__, Engine.__name__)


# %%
# Example Colab cell execution order:
# !git clone https://github.com/Hassan092-prog/Anomaly_inspect.git /content/Anomaly_inspect
# %cd /content/Anomaly_inspect
# from notebooks.colab_setup import (
#     check_runtime,
#     install_pinned_research_deps,
#     mount_drive_and_link_dirs,
#     verify_anomalib_setup,
# )
# check_runtime()
# mount_drive_and_link_dirs()
# install_pinned_research_deps()
# verify_anomalib_setup()
