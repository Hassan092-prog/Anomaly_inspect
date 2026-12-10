"""Diagnostic: EfficientAD-S inference and training-step speed under PyTorch determinism settings.

Why this exists: on a Colab T4 the Sprint 3 EfficientAD-S rows show ~245 ms per image and
~0.87 s per training step, only ~3x faster than a 4-core CPU, while PatchCore gets ~15-25x
from the same GPU. The suspect is ``research.common.seed.set_seed(deterministic=True)``, which
sets ``cudnn.deterministic=True``, ``cudnn.benchmark=False`` and
``torch.use_deterministic_algorithms(True)``. Those flags only change GPU kernel selection,
so this probe must run on the GPU to answer the question.

It uses random inputs and Anomalib's own ``EfficientAdModel`` forward (eval mode for latency,
train mode + Adam step for training), so it needs no dataset and never touches
``results/results.csv``. It is a measurement aid, not a benchmark result.

Usage (Colab GPU)::

    python -m research.benchmarks.efficientad_speed_probe --device cuda

Result on a Colab T4 (2026-12-10): deterministic 238 ms / 0.71 s per step vs non-deterministic
230 ms / 0.66 s, so determinism is not the cause. ``--torch-profile PATH`` writes a per-submodule
and per-operator breakdown to find what is::

    python -m research.benchmarks.efficientad_speed_probe --device cuda \
        --torch-profile runs/logs/efficientad_torch_profile.txt
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize

from research.common.seed import set_seed

# (name, deterministic, cudnn.benchmark). "current" mirrors what every runner does today.
PROBE_SETTINGS: tuple[tuple[str, bool, bool], ...] = (
    ("current_deterministic", True, False),
    ("nondeterministic", False, False),
    ("nondeterministic_cudnn_benchmark", False, True),
)


@dataclass(frozen=True)
class ProbeRow:
    setting: str
    deterministic: bool
    cudnn_benchmark: bool
    device: str
    image_size: int
    eval_ms_p50: float
    eval_ms_p95: float
    train_step_s_p50: float
    hours_per_category_2000_steps: float
    hours_per_category_70000_steps: float


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_model(device: torch.device, image_size: int) -> EfficientAdModel:
    """EfficientAD-S as configured in ``research/configs/efficientad_bottle.yaml``."""
    if image_size < 256:
        # The autoencoder's last encoder conv (kernel 8 after five stride-2 convs) needs 256.
        raise ValueError(f"EfficientAD needs image_size >= 256, got {image_size}")
    model = EfficientAdModel(
        teacher_out_channels=384, model_size=EfficientAdModelSize.S, padding=False, pad_maps=True
    )
    # Non-zero normalisation stats so the same code paths run as after real training.
    with torch.no_grad():
        model.mean_std["mean"].zero_()
        model.mean_std["std"].fill_(1.0)
        for key in model.quantiles:
            model.quantiles[key].fill_(1.0 if key.startswith("qb") else 0.5)
    return model.to(device)


def probe_setting(
    name: str,
    deterministic: bool,
    cudnn_benchmark: bool,
    *,
    device: torch.device,
    image_size: int = 256,
    warmup: int = 10,
    eval_runs: int = 50,
    train_steps: int = 20,
) -> ProbeRow:
    """Time eval forward (batch 1) and full training steps under one determinism setting."""
    set_seed(0, deterministic=deterministic)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    model = _build_model(device, image_size)
    x = torch.rand((1, 3, image_size, image_size), device=device)
    x_penalty = torch.rand((1, 3, image_size, image_size), device=device)

    model.eval()
    eval_ms: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        for _ in range(eval_runs):
            _sync(device)
            t0 = time.perf_counter()
            model(x)
            _sync(device)
            eval_ms.append((time.perf_counter() - t0) * 1000.0)

    # Same optimiser as Anomalib's EfficientAd.configure_optimizers.
    model.train()
    model.teacher.eval()
    optimizer = torch.optim.Adam(
        list(model.student.parameters()) + list(model.ae.parameters()),
        lr=1e-4,
        weight_decay=1e-5,
    )
    step_s: list[float] = []
    for i in range(train_steps + 2):  # first 2 steps are warm-up
        _sync(device)
        t0 = time.perf_counter()
        losses = model(x, x_penalty)
        assert isinstance(losses, tuple)
        loss = losses[0] + losses[1] + losses[2]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        _sync(device)
        if i >= 2:
            step_s.append(time.perf_counter() - t0)

    eval_arr = np.asarray(eval_ms)
    step_p50 = float(np.percentile(step_s, 50))
    return ProbeRow(
        setting=name,
        deterministic=deterministic,
        cudnn_benchmark=cudnn_benchmark,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        image_size=image_size,
        eval_ms_p50=float(np.percentile(eval_arr, 50)),
        eval_ms_p95=float(np.percentile(eval_arr, 95)),
        train_step_s_p50=step_p50,
        hours_per_category_2000_steps=step_p50 * 2000 / 3600,
        hours_per_category_70000_steps=step_p50 * 70000 / 3600,
    )


def run_probe(
    *,
    device: str = "cuda",
    image_size: int = 256,
    warmup: int = 10,
    eval_runs: int = 50,
    train_steps: int = 20,
) -> list[ProbeRow]:
    """Run every setting in :data:`PROBE_SETTINGS` and restore deterministic mode afterwards."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; this probe is meant for a GPU.")
    torch_device = torch.device(device)
    rows = [
        probe_setting(
            name,
            det,
            bench,
            device=torch_device,
            image_size=image_size,
            warmup=warmup,
            eval_runs=eval_runs,
            train_steps=train_steps,
        )
        for name, det, bench in PROBE_SETTINGS
    ]
    set_seed(0, deterministic=True)
    torch.backends.cudnn.benchmark = False
    return rows


def write_rows(rows: list[ProbeRow], path: Path) -> None:
    """Append rows to a CSV (header written once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(rows[0])))
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _time_ms(fn: Callable[[], object], device: torch.device, warmup: int, runs: int) -> float:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times, 50))


def torch_profile_report(
    *, device: str = "cuda", image_size: int = 256, warmup: int = 5, runs: int = 10
) -> str:
    """Explain where EfficientAD-S eval time goes, under the runners' deterministic settings.

    Three parts: the software/GPU environment, a per-submodule p50 breakdown (teacher, student,
    autoencoder, full forward), and the top operators from ``torch.profiler``.
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; this profile is meant for a GPU.")
    torch_device = torch.device(device)
    set_seed(0, deterministic=True)
    torch.backends.cudnn.benchmark = False
    model = _build_model(torch_device, image_size).eval()
    x = torch.rand((1, 3, image_size, image_size), device=torch_device)

    lines = [
        f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"cudnn={torch.backends.cudnn.version()} device={device}",
    ]
    if torch_device.type == "cuda":
        props = torch.cuda.get_device_properties(torch_device)
        lines.append(
            f"gpu={props.name} capability={props.major}.{props.minor} "
            f"sm_count={props.multi_processor_count} "
            f"arch_list={','.join(torch.cuda.get_arch_list())}"
        )
    lines.append(
        f"deterministic=True cudnn.benchmark=False image_size={image_size} params="
        f"teacher:{sum(p.numel() for p in model.teacher.parameters())} "
        f"student:{sum(p.numel() for p in model.student.parameters())} "
        f"ae:{sum(p.numel() for p in model.ae.parameters())}"
    )

    with torch.no_grad():
        parts = {
            "teacher": lambda: model.teacher(x),
            "student": lambda: model.student(x),
            "autoencoder": lambda: model.ae(x, x.shape[-2:]),
            "full_forward": lambda: model(x),
        }
        lines.append("\nsubmodule p50 ms:")
        for name, fn in parts.items():
            lines.append(f"  {name:13s} {_time_ms(fn, torch_device, warmup, runs):9.2f}")

        activities = [torch.profiler.ProfilerActivity.CPU]
        sort_by = "cpu_time_total"
        if torch_device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            sort_by = "cuda_time_total"
        with torch.profiler.profile(activities=activities) as prof:
            for _ in range(runs):
                model(x)
            _sync(torch_device)
    lines.append(f"\ntop operators over {runs} full forwards (sorted by {sort_by}):")
    lines.append(prof.key_averages().table(sort_by=sort_by, row_limit=15))

    set_seed(0, deterministic=True)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--eval-runs", type=int, default=50)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("runs/logs/efficientad_speed_probe.csv"))
    parser.add_argument(
        "--torch-profile",
        type=Path,
        default=None,
        help="Instead of the timing table, write a where-does-the-time-go report to this path.",
    )
    args = parser.parse_args()

    if args.torch_profile is not None:
        report = torch_profile_report(device=args.device, image_size=args.image_size)
        args.torch_profile.parent.mkdir(parents=True, exist_ok=True)
        args.torch_profile.write_text(report + "\n", encoding="utf-8")
        print(report)
        print(f"\nwritten to {args.torch_profile}")
        return

    rows = run_probe(
        device=args.device,
        image_size=args.image_size,
        eval_runs=args.eval_runs,
        train_steps=args.train_steps,
    )
    write_rows(rows, args.out)
    print(f"{'setting':34s} {'eval p50 ms':>11s} {'step p50 s':>10s} {'h@2k':>6s} {'h@70k':>7s}")
    for r in rows:
        print(
            f"{r.setting:34s} {r.eval_ms_p50:11.1f} {r.train_step_s_p50:10.3f} "
            f"{r.hours_per_category_2000_steps:6.2f} {r.hours_per_category_70000_steps:7.1f}"
        )
    print(f"device={rows[0].device}; appended to {args.out}")


if __name__ == "__main__":
    main()
