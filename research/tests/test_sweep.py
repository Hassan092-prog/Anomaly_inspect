"""Tests for the resumable benchmark sweep orchestrator (``T-013``)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from research.benchmarks.sweep import (
    _main as sweep_main,
)
from research.benchmarks.sweep import (
    build_sweep_jobs,
    config_sweep_key,
    load_completed_keys,
    load_sweep_spec,
    resolve_base_configs,
    row_sweep_key,
    run_sweep,
)
from research.common.config import ExperimentConfig, FusionConfig, load_config
from research.common.results import (
    ResultRow,
    append_result_row,
    read_results,
    utc_timestamp_iso,
)
from research.data.datasets import MVTEC_CATEGORIES, VISA_CATEGORIES


def _make_fake_runner(
    *,
    fail_categories: set[str] | None = None,
    exc_cls: type[BaseException] = RuntimeError,
    executed_log: list[str] | None = None,
):
    """Build a mock ``run_from_config`` writing schema-valid CSV rows."""

    def _runner(
        cfg: ExperimentConfig,
        *,
        device: str | None = None,
        write_results: bool = True,
        profile: bool = True,
    ) -> ResultRow:
        del device, profile
        if fail_categories and cfg.data.category in fail_categories:
            raise exc_cls(f"Injected failure on {cfg.data.category}")
        if executed_log is not None:
            executed_log.append(cfg.experiment_name)
        row = ResultRow(
            run_id=cfg.experiment_name,
            git_sha="testsha",
            timestamp=utc_timestamp_iso(),
            model=cfg.model.name,
            backbone=cfg.model.backbone,
            dataset=cfg.data.dataset,
            category=cfg.data.category,
            k_shot=cfg.data.k_shot,
            seed=cfg.seed,
            shift=cfg.shift.corruption,
            severity=cfg.shift.severity,
            fusion=cfg.fusion.method,
            fusion_signals="+".join(cfg.fusion.signals),
            threshold_type=cfg.threshold_method,
            device="cpu",
            image_auroc=0.95,
            pixel_auroc=0.90,
            aupro=0.85,
            f1_max_image=0.92,
            f1_max_pixel=0.75,
        )
        if write_results:
            append_result_row(row, cfg.results_csv)
        return row

    return _runner


def test_build_sweep_jobs_expands_datasets_and_syncs_winclip_class_name() -> None:
    """Expanding baseline models covers all 15 MVTec categories and sets WinCLIP class_name."""
    spec = load_sweep_spec("research/configs/sweep_mvtec_baselines.yaml")
    base_configs = resolve_base_configs(
        models=spec.models,
        model_config_overrides=spec.model_configs,
    )
    jobs = build_sweep_jobs(
        base_configs,
        datasets=spec.datasets,
        categories=spec.categories,
        seeds=spec.seeds,
    )
    assert len(jobs) == 3 * len(MVTEC_CATEGORIES)

    winclip_jobs = [job for job in jobs if job.model.name == "winclip"]
    assert len(winclip_jobs) == len(MVTEC_CATEGORIES)
    assert all(job.data.k_shot == 0 for job in winclip_jobs)
    assert {job.model.params["class_name"] for job in winclip_jobs} == set(MVTEC_CATEGORIES)
    assert all(job.model.params["class_name"] == job.data.category for job in winclip_jobs)

    visa_jobs = build_sweep_jobs(
        [load_config("research/configs/patchcore_bottle.yaml")],
        datasets=("visa",),
        categories=("all",),
    )
    assert [job.data.category for job in visa_jobs] == list(VISA_CATEGORIES)


def test_visa_sweep_config_expands_all_categories_and_models() -> None:
    """The checked-in VisA sweep covers all 12 categories for all three baselines."""
    spec = load_sweep_spec("research/configs/sweep_visa_baselines.yaml")
    assert spec.datasets == ("visa",)
    base_configs = resolve_base_configs(
        models=spec.models,
        model_config_overrides=spec.model_configs,
    )
    jobs = build_sweep_jobs(
        base_configs,
        datasets=spec.datasets,
        categories=spec.categories,
        seeds=spec.seeds,
    )
    assert len(jobs) == 3 * len(VISA_CATEGORIES)
    assert {job.data.category for job in jobs} == set(VISA_CATEGORIES)
    assert {job.data.dataset for job in jobs} == {"visa"}

    winclip_jobs = [job for job in jobs if job.model.name == "winclip"]
    assert all(job.data.k_shot == 0 for job in winclip_jobs)
    assert all(job.model.params["class_name"] == job.data.category for job in winclip_jobs)
    trained_jobs = [job for job in jobs if job.model.name in {"patchcore", "efficientad_s"}]
    assert all(job.data.k_shot == "full" for job in trained_jobs)


def test_build_sweep_jobs_rejects_invalid_category_or_shift() -> None:
    """Reject unknown dataset/category combinations upfront and handle scalar strings cleanly."""
    base = [load_config("research/configs/patchcore_bottle.yaml")]
    scalar_map_jobs = build_sweep_jobs(
        base,
        datasets=("mvtec",),
        categories={"mvtec": "bottle"},  # type: ignore[arg-type]
    )
    assert [job.data.category for job in scalar_map_jobs] == ["bottle"]

    with pytest.raises(ValueError, match="Unknown category"):
        build_sweep_jobs(base, datasets=("visa",), categories=("bottle",))
    with pytest.raises(ValueError, match="Unknown dataset key"):
        build_sweep_jobs(base, datasets=("mvtec",), categories={"mvtech": ("bottle",)})
    with pytest.raises(ValueError, match="severity"):
        build_sweep_jobs(base, datasets=("mvtec",), categories=("bottle",), shifts=(("jpeg", 9),))
    with pytest.raises(ValueError, match="max_jobs must be >= 1"):
        run_sweep(scalar_map_jobs, max_jobs=0)


def test_sweep_resumes_after_interruption_without_recomputing_finished_rows(
    tmp_path: Path,
) -> None:
    """An interrupted sweep skips finished rows on restart and completes remaining ones."""
    results_csv = tmp_path / "results.csv"
    base = [load_config("research/configs/patchcore_bottle.yaml")]
    jobs = build_sweep_jobs(
        base,
        datasets=("mvtec",),
        categories=("bottle", "cable", "capsule", "carpet"),
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "runs",
        results_csv=results_csv,
    )

    first_log: list[str] = []
    failing_runner = _make_fake_runner(fail_categories={"capsule"}, executed_log=first_log)
    with pytest.raises(RuntimeError, match="capsule"):
        run_sweep(
            jobs,
            results_csv=results_csv,
            runner_fn=failing_runner,
            fail_fast=True,
        )

    assert first_log == [
        "patchcore_mvtec_bottle_kfull_seed0",
        "patchcore_mvtec_cable_kfull_seed0",
    ]
    assert len(read_results(results_csv)) == 2
    assert len(load_completed_keys(results_csv)) == 2

    resume_log: list[str] = []
    summary_path = tmp_path / "runs" / "sweep_summary.json"
    resumed = run_sweep(
        jobs,
        results_csv=results_csv,
        runner_fn=_make_fake_runner(executed_log=resume_log),
        summary_path=summary_path,
    )

    assert resumed.total_jobs == 4
    assert resumed.skipped_existing == 2
    assert resumed.succeeded == 2
    assert resumed.failed == 0
    assert resume_log == [
        "patchcore_mvtec_capsule_kfull_seed0",
        "patchcore_mvtec_carpet_kfull_seed0",
    ]

    all_rows = read_results(results_csv)
    assert len(all_rows) == 4
    assert [row.category for row in all_rows] == ["bottle", "cable", "capsule", "carpet"]

    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload["skipped_existing"] == 2
    assert summary_payload["succeeded"] == 2
    assert summary_payload["failed"] == 0


def test_sweep_non_fail_fast_dry_run_max_jobs_and_force(tmp_path: Path) -> None:
    """Verify non-fail-fast error capture, max_jobs throttling, dry-run, and force rerun."""
    results_csv = tmp_path / "results.csv"
    base = [load_config("research/configs/patchcore_bottle.yaml")]
    jobs = build_sweep_jobs(
        base,
        datasets=("mvtec",),
        categories=("bottle", "cable", "capsule"),
        results_csv=results_csv,
    )

    # max_jobs=1 runs only 'bottle'; 'cable' raises when max_jobs is removed in non-fail-fast mode.
    step1 = run_sweep(
        jobs,
        results_csv=results_csv,
        runner_fn=_make_fake_runner(),
        max_jobs=1,
    )
    assert step1.succeeded == 1
    assert step1.skipped_existing == 0

    dry = run_sweep(
        jobs,
        results_csv=results_csv,
        runner_fn=_make_fake_runner(),
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.skipped_existing == 1
    assert dry.succeeded == 0

    step2 = run_sweep(
        jobs,
        results_csv=results_csv,
        runner_fn=_make_fake_runner(fail_categories={"cable"}),
        fail_fast=False,
    )
    assert step2.skipped_existing == 1
    assert step2.succeeded == 1
    assert step2.failed == 1
    assert step2.errors[0].experiment_name == "patchcore_mvtec_cable_kfull_seed0"
    assert [row.category for row in read_results(results_csv)] == ["bottle", "capsule"]

    # Force mode re-runs all jobs regardless of existing CSV rows.
    forced_log: list[str] = []
    forced = run_sweep(
        jobs,
        results_csv=results_csv,
        runner_fn=_make_fake_runner(executed_log=forced_log),
        force=True,
    )
    assert forced.skipped_existing == 0
    assert forced.succeeded == 3
    assert len(forced_log) == 3


def test_sweep_keys_distinguish_fusion_signal_ablations() -> None:
    """Signal ablations share fusion='confidence' and must keep distinct resume keys."""
    base = load_config("research/configs/patchcore_bottle.yaml")
    cfg_sep = replace(
        base,
        model=replace(base.model, name="pc_layerwise"),
        fusion=FusionConfig(method="confidence", signals=("sep",)),
    )
    cfg_all = replace(
        base,
        model=replace(base.model, name="pc_layerwise"),
        fusion=FusionConfig(method="confidence", signals=("sep", "agree", "focus")),
    )
    assert config_sweep_key(cfg_sep) != config_sweep_key(cfg_all)
    fake_row = _make_fake_runner()(cfg_sep, write_results=False)
    assert row_sweep_key(fake_row) == config_sweep_key(cfg_sep)


def test_sweep_cli_dry_run_reads_existing_results_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --dry-run counts already-completed rows in results CSV without running jobs."""
    results_csv = tmp_path / "results.csv"
    cfg = load_config("research/configs/patchcore_bottle.yaml")
    _make_fake_runner()(replace(cfg, results_csv=str(results_csv)))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "research.benchmarks.sweep",
            "--models",
            "patchcore",
            "--datasets",
            "mvtec",
            "--categories",
            "bottle",
            "cable",
            "--results-csv",
            str(results_csv),
            "--dry-run",
        ],
    )
    sweep_main()
    stdout = capsys.readouterr().out
    assert "total=2 skipped=1 pending=1 succeeded=0 failed=0" in stdout

    # Passing --configs without --models should run the specified YAML model directly.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "research.benchmarks.sweep",
            "--configs",
            "research/configs/winclip_bottle.yaml",
            "--categories",
            "bottle",
            "--results-csv",
            str(results_csv),
            "--dry-run",
        ],
    )
    sweep_main()
    winclip_out = capsys.readouterr().out
    assert "total=1 skipped=0 pending=1 succeeded=0 failed=0" in winclip_out

    with pytest.raises(ValueError, match="requires k_shot >= 1"):
        build_sweep_jobs(
            [load_config("research/configs/patchcore_bottle.yaml")],
            categories=("bottle",),
            k_shots=(0,),
        )
