"""Checks for the EfficientAD speed probe.

The fast test swaps in a tiny stand-in model (EfficientAD's autoencoder needs 256x256 inputs,
which costs ~40 s per probe on CPU); the slow test runs the real Anomalib model.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from torch import nn

from research.benchmarks import efficientad_speed_probe as probe


class _TinyEfficientAdStandIn(nn.Module):
    """Mimics the EfficientAdModel interface the probe uses (teacher/student/ae, train losses)."""

    def __init__(self) -> None:
        super().__init__()
        self.teacher = nn.Conv2d(3, 2, 3)
        self.student = nn.Conv2d(3, 2, 3)
        self.ae = nn.Conv2d(3, 2, 3)

    def forward(
        self, x: torch.Tensor, x_penalty: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training:
            assert x_penalty is not None
            return (
                self.student(x).pow(2).mean(),
                self.ae(x).pow(2).mean(),
                self.student(x_penalty).pow(2).mean(),
            )
        return self.student(x)


def _assert_rows_and_state(rows: list[probe.ProbeRow], tmp_path: Path) -> None:
    assert [r.setting for r in rows] == [name for name, _, _ in probe.PROBE_SETTINGS]
    assert rows[0].deterministic is True and rows[0].cudnn_benchmark is False
    for r in rows:
        assert r.device == "cpu"
        assert r.eval_ms_p50 > 0 and r.train_step_s_p50 > 0
        assert r.hours_per_category_70000_steps == pytest.approx(
            r.hours_per_category_2000_steps * 35
        )

    # The probe must leave the process in the deterministic state the runners expect.
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    out = tmp_path / "probe.csv"
    probe.write_rows(rows, out)
    probe.write_rows(rows, out)
    with out.open() as fh:
        assert len(list(csv.DictReader(fh))) == 2 * len(rows)


def test_run_probe_mechanics_with_stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        probe, "_build_model", lambda device, image_size: _TinyEfficientAdStandIn().to(device)
    )
    rows = probe.run_probe(device="cpu", image_size=16, warmup=1, eval_runs=3, train_steps=2)
    _assert_rows_and_state(rows, tmp_path)


def test_run_probe_rejects_small_images() -> None:
    with pytest.raises(ValueError, match="256"):
        probe.run_probe(device="cpu", image_size=128)


class _StandInAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3)

    def forward(self, x: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        return self.conv(x)


def test_torch_profile_report_sections_with_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(device: torch.device, image_size: int) -> nn.Module:
        model = _TinyEfficientAdStandIn()
        model.ae = _StandInAutoencoder()
        return model.to(device)

    monkeypatch.setattr(probe, "_build_model", build)
    report = probe.torch_profile_report(device="cpu", image_size=16, warmup=1, runs=2)

    assert report.startswith("torch=")
    for part in ("teacher", "student", "autoencoder", "full_forward", "top operators"):
        assert part in report
    assert "aten::" in report  # the torch.profiler operator table is present
    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.slow
def test_run_probe_real_efficientad_cpu(tmp_path: Path) -> None:
    rows = probe.run_probe(device="cpu", image_size=256, warmup=1, eval_runs=2, train_steps=1)
    _assert_rows_and_state(rows, tmp_path)
