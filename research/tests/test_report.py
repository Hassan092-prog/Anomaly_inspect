"""Unit and integration tests for CSV aggregation and plotting (``T-016``)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from research.analysis.aggregate import (
    build_macro_summary,
    build_shift_degradation,
    coalesce_rows,
    render_markdown_report,
)
from research.analysis.report import _main as report_main
from research.analysis.report import generate_report
from research.common.results import ResultRow, append_result_row

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _row(
    *,
    run_id: str = "r1",
    timestamp: str = "2026-11-28T01:00:00+00:00",
    model: str = "patchcore",
    backbone: str = "wide_resnet50_2",
    dataset: str = "mvtec",
    category: str = "bottle",
    k_shot: int | str = "full",
    seed: int = 0,
    shift: str = "none",
    severity: int = 0,
    fusion: str = "none",
    fusion_signals: str = "",
    threshold_type: str = "val_p99",
    image_auroc: float | None = 0.98,
    pixel_auroc: float | None = 0.96,
    aupro: float | None = 0.90,
    f1_max_image: float | None = 0.97,
    f1_max_pixel: float | None = 0.72,
    latency_ms_p50: float | None = None,
    latency_ms_p95: float | None = None,
    peak_mem_mb: float | None = None,
    bank_size_mb: float | None = 120.0,
    notes: str = "",
) -> ResultRow:
    return ResultRow(
        run_id=run_id,
        git_sha="deadbeef",
        timestamp=timestamp,
        model=model,
        backbone=backbone,
        dataset=dataset,
        category=category,
        k_shot=k_shot,
        seed=seed,
        shift=shift,
        severity=severity,
        fusion=fusion,
        fusion_signals=fusion_signals,
        threshold_type=threshold_type,
        device="cpu",
        image_auroc=image_auroc,
        pixel_auroc=pixel_auroc,
        aupro=aupro,
        f1_max_image=f1_max_image,
        f1_max_pixel=f1_max_pixel,
        latency_ms_p50=latency_ms_p50,
        latency_ms_p95=latency_ms_p95,
        peak_mem_mb=peak_mem_mb,
        bank_size_mb=bank_size_mb,
        notes=notes,
    )


def test_coalesce_merges_metric_and_profile_only_rows() -> None:
    """Split eval + profile-only rows for one condition merge without losing fields."""
    eval_row = _row(
        run_id="eval_bottle",
        timestamp="2026-11-28T01:15:00+00:00",
        image_auroc=1.0,
        aupro=0.92,
        latency_ms_p50=None,
        notes="n_test=83",
    )
    prof_row = _row(
        run_id="profile_bottle",
        timestamp="2026-11-28T01:36:00+00:00",
        image_auroc=None,
        pixel_auroc=None,
        aupro=None,
        f1_max_image=None,
        f1_max_pixel=None,
        latency_ms_p50=679.36,
        latency_ms_p95=818.99,
        peak_mem_mb=1068.87,
        notes="profile_only=true",
    )
    merged = coalesce_rows([prof_row, eval_row])
    assert len(merged) == 1
    item = merged[0]
    assert item.image_auroc == pytest.approx(1.0)
    assert item.aupro == pytest.approx(0.92)
    assert item.latency_ms_p50 == pytest.approx(679.36)
    assert item.peak_mem_mb == pytest.approx(1068.87)
    assert "n_test=83" in item.notes and "profile_only=true" in item.notes

    # Distinct hardware strings (e.g., CPU vs CUDA) must remain isolated in coalesce_rows.
    cuda_row = ResultRow(
        run_id="eval_bottle_cuda",
        git_sha="deadbeef",
        timestamp="2026-11-28T02:00:00+00:00",
        model="patchcore",
        backbone="wide_resnet50_2",
        dataset="mvtec",
        category="bottle",
        k_shot="full",
        seed=0,
        shift="none",
        severity=0,
        fusion="none",
        fusion_signals="",
        threshold_type="val_p99",
        device="cuda",
        image_auroc=1.0,
        aupro=0.92,
        latency_ms_p50=15.0,
    )
    split_hw = coalesce_rows([eval_row, prof_row, cuda_row])
    assert len(split_hw) == 2
    assert sorted(r.latency_ms_p50 for r in split_hw if r.latency_ms_p50 is not None) == [
        15.0,
        679.36,
    ]


def test_macro_average_averages_seeds_before_categories_and_marks_oracle() -> None:
    """Unbalanced seed counts per category must give equal weight to every category."""
    rows = [
        _row(run_id="b_s0", category="bottle", seed=0, aupro=0.90),
        _row(run_id="b_s1", category="bottle", seed=1, aupro=0.80),
        _row(run_id="c_s0", category="cable", seed=0, aupro=0.60, f1_max_pixel=None),
    ]
    macro = build_macro_summary(rows)
    assert len(macro) == 1
    # Category means are bottle=0.85, cable=0.60 -> macro mean must be 0.725 (not 2.3/3).
    assert macro[0].n_categories == 2
    assert macro[0].n_seeds == 2
    assert macro[0].aupro is not None
    assert macro[0].aupro.mean == pytest.approx(0.725)

    md = render_markdown_report(rows)
    assert "(oracle)" in md
    assert "TBD" in md  # missing latency renders as TBD, never 0


def test_generate_report_tables_and_all_figures_from_csv(tmp_path: Path) -> None:
    """Regenerate all Markdown/CSV tables and 5 PNG plots strictly from a CSV file."""
    csv_path = tmp_path / "results.csv"
    rows = [
        # Clean baselines (PatchCore full, EfficientAD-S full, WinCLIP k=0 + few-shot k=1,5)
        _row(
            run_id="pc_bottle",
            model="patchcore",
            category="bottle",
            k_shot="full",
            image_auroc=0.99,
            pixel_auroc=0.98,
            aupro=0.92,
            latency_ms_p50=250.0,
        ),
        _row(
            run_id="pc_cable",
            model="patchcore",
            category="cable",
            k_shot="full",
            image_auroc=0.96,
            pixel_auroc=0.95,
            aupro=0.88,
            latency_ms_p50=260.0,
        ),
        _row(
            run_id="ead_bottle",
            model="efficientad_s",
            backbone="pdn_small",
            category="bottle",
            k_shot="full",
            image_auroc=0.98,
            pixel_auroc=0.97,
            aupro=0.91,
            latency_ms_p50=40.0,
            bank_size_mb=12.0,
        ),
        _row(
            run_id="wc_k0",
            model="winclip",
            backbone="ViT-B-16-plus-240",
            category="bottle",
            k_shot=0,
            image_auroc=0.94,
            pixel_auroc=0.91,
            aupro=0.82,
            latency_ms_p50=180.0,
            bank_size_mb=1.5,
        ),
        _row(
            run_id="wc_k1",
            model="winclip",
            backbone="ViT-B-16-plus-240",
            category="bottle",
            k_shot=1,
            seed=0,
            image_auroc=0.95,
            pixel_auroc=0.92,
            aupro=0.85,
        ),
        _row(
            run_id="wc_k1_s1",
            model="winclip",
            backbone="ViT-B-16-plus-240",
            category="bottle",
            k_shot=1,
            seed=1,
            image_auroc=0.94,
            pixel_auroc=0.91,
            aupro=0.81,
        ),
        _row(
            run_id="wc_k5",
            model="winclip",
            backbone="ViT-B-16-plus-240",
            category="bottle",
            k_shot=5,
            image_auroc=0.97,
            pixel_auroc=0.94,
            aupro=0.88,
        ),
        # Image-only baseline row missing localization & latency (tests missing bar + eff axis).
        _row(
            run_id="img_only",
            model="clip_zero",
            backbone="ViT-B-16",
            category="bottle",
            k_shot=0,
            image_auroc=0.89,
            pixel_auroc=None,
            aupro=None,
            f1_max_pixel=None,
            latency_ms_p50=35.0,
        ),
        # Shifted condition paired with PatchCore clean bottle
        _row(
            run_id="pc_bottle_blur2",
            model="patchcore",
            category="bottle",
            k_shot="full",
            shift="gaussian_blur",
            severity=2,
            image_auroc=0.90,
            pixel_auroc=0.88,
            aupro=0.72,
        ),
    ]
    for r in rows:
        append_result_row(r, csv_path)

    drops = build_shift_degradation(rows)
    assert len(drops) == 1
    assert drops[0].aupro_rel_drop == pytest.approx((0.92 - 0.72) / 0.92)

    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    artifacts = generate_report([csv_path], tables_dir=tables_dir, figures_dir=figures_dir)

    assert artifacts.raw_row_count == len(rows)
    expected_tables = {
        "summary.md",
        "macro_summary.csv",
        "per_category.csv",
        "shift_degradation.csv",
    }
    assert {p.name for p in artifacts.table_paths} == expected_tables

    expected_figures = {
        "baseline_macro_comparison.png",
        "per_category_aupro.png",
        "efficiency_vs_aupro.png",
        "few_shot_curves.png",
        "shift_degradation.png",
    }
    assert {p.name for p in artifacts.figure_paths} == expected_figures
    for fig_path in artifacts.figure_paths:
        assert fig_path.read_bytes().startswith(_PNG_MAGIC)

    with (tables_dir / "macro_summary.csv").open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) >= 5
    assert "f1_max_image_oracle_mean" in csv_rows[0]


def test_report_cli_handles_empty_csv_and_checked_in_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI handles missing/empty CSV cleanly and runs on checked-in results/results.csv."""
    empty_csv = tmp_path / "missing.csv"
    empty_tables = tmp_path / "empty_tables"
    empty_figs = tmp_path / "empty_figs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "research.analysis.report",
            "--csv",
            str(empty_csv),
            "--tables-dir",
            str(empty_tables),
            "--figures-dir",
            str(empty_figs),
        ],
    )
    report_main()
    out = capsys.readouterr().out
    assert "rows=0 tables=4 figures=0" in out
    assert "TBD" in (empty_tables / "summary.md").read_text(encoding="utf-8")

    # Smoke-run on real repository results/results.csv if present (written into tmp_path).
    real_csv = Path("results/results.csv")
    if real_csv.is_file():
        real_art = generate_report(
            [real_csv],
            tables_dir=tmp_path / "real_tables",
            figures_dir=tmp_path / "real_figs",
        )
        assert real_art.raw_row_count >= 1
        assert len(real_art.figure_paths) >= 1
