"""Resumable multi-model, multi-dataset benchmark sweep orchestrator (``T-013``)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import yaml  # type: ignore[import-untyped]

from research.benchmarks.efficientad_runner import validate_efficientad_config
from research.benchmarks.run import run_from_config
from research.benchmarks.winclip_runner import validate_winclip_config
from research.common.config import (
    VALID_DATASETS,
    VALID_SHIFTS,
    ExperimentConfig,
    load_config,
    validate_config,
)
from research.common.results import (
    DEFAULT_RESULTS_PATH,
    ResultRow,
    read_results,
)
from research.data.datasets import DATASET_CATEGORIES

DEFAULT_MODEL_CONFIGS: dict[str, Path] = {
    "patchcore": Path("research/configs/patchcore_bottle.yaml"),
    "efficientad_s": Path("research/configs/efficientad_bottle.yaml"),
    "efficientad": Path("research/configs/efficientad_bottle.yaml"),
    "winclip": Path("research/configs/winclip_bottle.yaml"),
}

SweepKey = tuple[str, str, str, str, str, int, str, int, str, str, str]


@dataclass(frozen=True)
class SweepSpec:
    """Declarative sweep matrix specification loaded from YAML."""

    models: tuple[str, ...] = ("patchcore",)
    datasets: tuple[str, ...] = ("mvtec",)
    categories: tuple[str, ...] | dict[str, tuple[str, ...]] | None = None
    k_shots: tuple[int | str, ...] | None = None
    seeds: tuple[int, ...] = (0,)
    shifts: tuple[tuple[str, int], ...] | None = None
    data_dir: str | None = None
    imagenet_dir: str | None = None
    output_dir: str = "runs"
    results_csv: str = str(DEFAULT_RESULTS_PATH)
    model_configs: dict[str, str] = None  # type: ignore[assignment]
    class_names: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.model_configs is None:
            object.__setattr__(self, "model_configs", {})
        if self.class_names is None:
            object.__setattr__(self, "class_names", {})


@dataclass(frozen=True)
class SweepError:
    """Recorded failure details for one job in a non-fail-fast sweep."""

    job_index: int
    experiment_name: str
    key: SweepKey
    error_type: str
    message: str


@dataclass(frozen=True)
class SweepReport:
    """Structured execution summary for a completed or partial sweep run."""

    results_csv: Path
    total_jobs: int
    skipped_existing: int
    succeeded: int
    failed: int
    executed_rows: tuple[ResultRow, ...]
    errors: tuple[SweepError, ...]
    elapsed_s: float
    dry_run: bool = False


def row_sweep_key(row: ResultRow) -> SweepKey:
    """Extract the unique condition key from a ``ResultRow``."""
    return (
        row.model,
        row.backbone,
        row.dataset,
        row.category,
        str(row.k_shot),
        int(row.seed),
        row.shift,
        int(row.severity),
        row.fusion,
        row.fusion_signals,
        row.threshold_type,
    )


def config_sweep_key(cfg: ExperimentConfig) -> SweepKey:
    """Extract the matching condition key from an ``ExperimentConfig``."""
    return (
        cfg.model.name,
        cfg.model.backbone,
        cfg.data.dataset,
        cfg.data.category,
        str(cfg.data.k_shot),
        int(cfg.seed),
        cfg.shift.corruption,
        int(cfg.shift.severity),
        cfg.fusion.method,
        "+".join(cfg.fusion.signals),
        cfg.threshold_method,
    )


def is_row_complete(row: ResultRow) -> bool:
    """Return True if a CSV row reflects a completed benchmark evaluation."""
    return row.image_auroc is not None


def load_completed_keys(results_csv: str | Path = DEFAULT_RESULTS_PATH) -> set[SweepKey]:
    """Load condition keys already completed in ``results_csv``."""
    rows = read_results(results_csv)
    return {row_sweep_key(row) for row in rows if is_row_complete(row)}


def _parse_k_shot_value(raw: int | str) -> int | str:
    if isinstance(raw, bool):
        raise ValueError(f"k_shot cannot be a boolean, got {raw!r}")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"k_shot must be >= 0 or 'full', got {raw!r}")
        return raw
    text = str(raw).strip()
    if text == "full":
        return "full"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"k_shot must be 'full' or a non-negative integer, got {raw!r}") from exc
    if parsed < 0:
        raise ValueError(f"k_shot must be >= 0 or 'full', got {raw!r}")
    return parsed


def load_sweep_spec(path: str | Path) -> SweepSpec:
    """Load and validate a sweep YAML specification into a ``SweepSpec``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Sweep spec {path} must deserialize to a mapping")

    models_raw = raw.get("models", ("patchcore",))
    if isinstance(models_raw, str) or not isinstance(models_raw, Sequence):
        raise ValueError("sweep.models must be a non-empty list of model names")
    models = tuple(str(m) for m in models_raw)
    if not models:
        raise ValueError("sweep.models must not be empty")

    datasets_raw = raw.get("datasets", ("mvtec",))
    if isinstance(datasets_raw, str) or not isinstance(datasets_raw, Sequence):
        raise ValueError("sweep.datasets must be a non-empty list of dataset names")
    datasets = tuple(str(d) for d in datasets_raw)
    if not datasets:
        raise ValueError("sweep.datasets must not be empty")

    raw_cats = raw.get("categories")
    categories: tuple[str, ...] | dict[str, tuple[str, ...]] | None
    if raw_cats is None:
        categories = None
    elif isinstance(raw_cats, Mapping):
        unknown_ds = [str(k) for k in raw_cats if str(k) not in VALID_DATASETS]
        if unknown_ds:
            raise ValueError(f"Unknown dataset key(s) in sweep.categories: {unknown_ds}")
        categories = {
            str(k): ((str(v),) if isinstance(v, str) else tuple(str(c) for c in v))
            for k, v in raw_cats.items()
        }
    elif isinstance(raw_cats, str):
        categories = None if raw_cats == "all" else (raw_cats,)
    elif isinstance(raw_cats, Sequence):
        parsed_cats = tuple(str(c) for c in raw_cats)
        categories = None if parsed_cats == ("all",) else parsed_cats
    else:
        raise ValueError(f"Invalid sweep.categories value: {raw_cats!r}")

    raw_k = raw.get("k_shots")
    k_shots: tuple[int | str, ...] | None
    if raw_k is None:
        k_shots = None
    elif isinstance(raw_k, (str, int)) and not isinstance(raw_k, bool):
        k_shots = (_parse_k_shot_value(raw_k),)
    elif isinstance(raw_k, Sequence) and not isinstance(raw_k, bytes):
        k_shots = tuple(_parse_k_shot_value(item) for item in raw_k)
        if not k_shots:
            raise ValueError("sweep.k_shots must not be empty when provided")
    else:
        raise ValueError(f"Invalid sweep.k_shots value: {raw_k!r}")

    raw_seeds = raw.get("seeds", (0,))
    seeds: tuple[int, ...]
    if isinstance(raw_seeds, int) and not isinstance(raw_seeds, bool):
        seeds = (int(raw_seeds),)
    elif isinstance(raw_seeds, Sequence) and not isinstance(raw_seeds, (str, bytes)):
        seeds = tuple(int(s) for s in raw_seeds)
    else:
        raise ValueError(f"Invalid sweep.seeds value: {raw_seeds!r}")
    if not seeds:
        raise ValueError("sweep.seeds must not be empty")

    raw_shifts = raw.get("shifts")
    shifts: tuple[tuple[str, int], ...] | None = None
    if raw_shifts is not None:
        parsed_shifts: list[tuple[str, int]] = []
        for entry in raw_shifts:
            if isinstance(entry, Mapping):
                parsed_shifts.append((str(entry["corruption"]), int(entry.get("severity", 0))))
            elif (
                isinstance(entry, Sequence)
                and not isinstance(entry, (str, bytes))
                and len(entry) == 2
            ):
                parsed_shifts.append((str(entry[0]), int(entry[1])))
            else:
                raise ValueError(f"Invalid shift entry in sweep spec: {entry!r}")
        shifts = tuple(parsed_shifts)

    model_configs = {str(k): str(v) for k, v in dict(raw.get("model_configs", {})).items()}
    class_names = {str(k): str(v) for k, v in dict(raw.get("class_names", {})).items()}

    return SweepSpec(
        models=models,
        datasets=datasets,
        categories=categories,
        k_shots=k_shots,
        seeds=seeds,
        shifts=shifts,
        data_dir=str(raw["data_dir"]) if raw.get("data_dir") is not None else None,
        imagenet_dir=str(raw["imagenet_dir"]) if raw.get("imagenet_dir") is not None else None,
        output_dir=str(raw.get("output_dir", "runs")),
        results_csv=str(raw.get("results_csv", DEFAULT_RESULTS_PATH)),
        model_configs=model_configs,
        class_names=class_names,
    )


def resolve_base_configs(
    *,
    models: Sequence[str] | None = None,
    config_paths: Sequence[Path] | None = None,
    model_config_overrides: Mapping[str, str | Path] | None = None,
) -> list[ExperimentConfig]:
    """Load base ``ExperimentConfig`` objects for all target models."""
    configs: list[ExperimentConfig] = []
    if config_paths:
        loaded = [load_config(path) for path in config_paths]
        if models is None:
            return loaded
        by_name = {cfg.model.name: cfg for cfg in loaded}
        for model_name in models:
            if model_name not in by_name:
                raise ValueError(f"Model {model_name!r} not found in --configs ({sorted(by_name)})")
            configs.append(by_name[model_name])
        return configs

    target_models = list(models) if models is not None else ["patchcore"]
    overrides = model_config_overrides or {}
    for model_name in target_models:
        if model_name in overrides:
            cfg_path = Path(overrides[model_name])
        elif model_name in DEFAULT_MODEL_CONFIGS:
            cfg_path = DEFAULT_MODEL_CONFIGS[model_name]
        else:
            raise ValueError(
                f"Unknown model {model_name!r}; expected one of "
                f"{sorted(DEFAULT_MODEL_CONFIGS)} or pass explicit --configs"
            )
        configs.append(load_config(cfg_path))
    return configs


def _validate_job_config(job_cfg: ExperimentConfig) -> None:
    validate_config(job_cfg)
    if job_cfg.model.name == "winclip":
        validate_winclip_config(job_cfg)
        return
    if job_cfg.model.name in {"efficientad_s", "efficientad"}:
        validate_efficientad_config(job_cfg)
    if job_cfg.model.name in {"patchcore", "efficientad_s", "efficientad"} and (
        job_cfg.data.k_shot == 0
    ):
        raise ValueError(
            f"Model {job_cfg.model.name!r} requires k_shot >= 1 or 'full' (got k_shot=0)"
        )


def _expand_categories(
    dataset: str,
    categories: Sequence[str] | Mapping[str, Sequence[str]] | None,
) -> tuple[str, ...]:
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {VALID_DATASETS}")
    allowed = DATASET_CATEGORIES[dataset]
    if categories is None:
        return allowed
    if isinstance(categories, Mapping):
        unknown_ds = [str(k) for k in categories if str(k) not in VALID_DATASETS]
        if unknown_ds:
            raise ValueError(f"Unknown dataset key(s) in categories mapping: {unknown_ds}")
        val = categories.get(dataset, allowed)
        chosen = (val,) if isinstance(val, str) else tuple(val)
    elif isinstance(categories, str):
        chosen = (categories,)
    else:
        chosen = tuple(categories)
    if not chosen or chosen == ("all",):
        return allowed
    unknown = [cat for cat in chosen if cat not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown category/categories {unknown} for dataset {dataset!r} "
            f"(valid: {list(allowed)})"
        )
    return chosen


def build_sweep_jobs(
    base_configs: Sequence[ExperimentConfig],
    *,
    datasets: Sequence[str] | None = None,
    categories: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    k_shots: Sequence[int | str] | None = None,
    seeds: Sequence[int] | None = None,
    shifts: Sequence[tuple[str, int]] | None = None,
    data_dir: str | Path | None = None,
    imagenet_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    results_csv: str | Path | None = None,
    class_names: Mapping[str, str] | None = None,
) -> list[ExperimentConfig]:
    """Expand base model configs across datasets, categories, k-shots, seeds, and shifts."""
    if not base_configs:
        raise ValueError("build_sweep_jobs requires at least one base config")

    parsed_k_shots = (
        [_parse_k_shot_value(item) for item in k_shots] if k_shots is not None else None
    )
    target_seeds = [int(s) for s in seeds] if seeds is not None else None
    if target_seeds is not None and not target_seeds:
        raise ValueError("seeds must not be empty when provided")

    if shifts is not None:
        for corruption, severity in shifts:
            if corruption not in VALID_SHIFTS:
                raise ValueError(f"Unsupported shift corruption {corruption!r}")
            if corruption == "none" and severity != 0:
                raise ValueError("shift.corruption='none' requires severity=0")
            if corruption != "none" and not (1 <= severity <= 5):
                raise ValueError(f"shift.severity must be 1..5 for {corruption!r}, got {severity}")

    jobs: list[ExperimentConfig] = []
    seen_keys: set[SweepKey] = set()
    class_map = dict(class_names or {})

    for base_cfg in base_configs:
        ds_list = list(datasets) if datasets is not None else [base_cfg.data.dataset]
        k_list = parsed_k_shots if parsed_k_shots is not None else [base_cfg.data.k_shot]
        seed_list = target_seeds if target_seeds is not None else [base_cfg.seed]
        shift_list = (
            list(shifts)
            if shifts is not None
            else [(base_cfg.shift.corruption, base_cfg.shift.severity)]
        )

        for dataset in ds_list:
            cat_list = _expand_categories(dataset, categories)
            for category in cat_list:
                for k_shot in k_list:
                    for seed in seed_list:
                        for corruption, severity in shift_list:
                            params = dict(base_cfg.model.params)
                            if base_cfg.model.name == "winclip":
                                # Keep WinCLIP prompt class synced to category across sweeps.
                                params["class_name"] = class_map.get(category, category)
                            if base_cfg.model.name in {"efficientad_s", "efficientad"} and (
                                imagenet_dir is not None
                            ):
                                params["imagenet_dir"] = str(imagenet_dir)

                            exp_name = (
                                f"{base_cfg.model.name}_{dataset}_{category}_k{k_shot}_seed{seed}"
                            )
                            if corruption != "none":
                                exp_name = f"{exp_name}_{corruption}_s{severity}"

                            job_cfg = replace(
                                base_cfg,
                                experiment_name=exp_name,
                                seed=seed,
                                output_dir=(
                                    str(output_dir)
                                    if output_dir is not None
                                    else base_cfg.output_dir
                                ),
                                results_csv=(
                                    str(results_csv)
                                    if results_csv is not None
                                    else base_cfg.results_csv
                                ),
                                data=replace(
                                    base_cfg.data,
                                    dataset=dataset,  # type: ignore[arg-type]
                                    category=category,
                                    data_dir=(
                                        str(data_dir)
                                        if data_dir is not None
                                        else base_cfg.data.data_dir
                                    ),
                                    k_shot=k_shot,
                                ),
                                model=replace(base_cfg.model, params=params),
                                shift=replace(
                                    base_cfg.shift,
                                    corruption=corruption,
                                    severity=severity,
                                ),
                            )
                            _validate_job_config(job_cfg)
                            key = config_sweep_key(job_cfg)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                jobs.append(job_cfg)

    return jobs


def _release_device_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sweep(
    jobs: Sequence[ExperimentConfig],
    *,
    results_csv: str | Path = DEFAULT_RESULTS_PATH,
    runner_fn: Callable[..., ResultRow] = run_from_config,
    device: str | None = None,
    profile: bool = True,
    force: bool = False,
    dry_run: bool = False,
    fail_fast: bool = False,
    max_jobs: int | None = None,
    summary_path: Path | None = None,
) -> SweepReport:
    """Execute ``jobs`` while skipping conditions already completed in ``results_csv``."""
    if max_jobs is not None and max_jobs < 1:
        raise ValueError(f"max_jobs must be >= 1 when provided, got {max_jobs}")
    target_csv = Path(results_csv)
    completed_keys = set() if force else load_completed_keys(target_csv)

    t_start = time.perf_counter()
    skipped_existing = 0
    executed_rows: list[ResultRow] = []
    errors: list[SweepError] = []
    attempts = 0

    for idx, raw_job in enumerate(jobs):
        job = replace(raw_job, results_csv=str(target_csv))
        key = config_sweep_key(job)

        if not force and key in completed_keys:
            skipped_existing += 1
            continue

        if max_jobs is not None and attempts >= max_jobs:
            break

        attempts += 1
        if dry_run:
            continue

        try:
            row = runner_fn(
                job,
                device=device,
                write_results=True,
                profile=profile,
            )
            executed_rows.append(row)
            completed_keys.add(key)
            completed_keys.add(row_sweep_key(row))
        except Exception as exc:
            err = SweepError(
                job_index=idx,
                experiment_name=job.experiment_name,
                key=key,
                error_type=type(exc).__name__,
                message=str(exc),
            )
            errors.append(err)
            if fail_fast:
                raise
        finally:
            _release_device_memory()

    report = SweepReport(
        results_csv=target_csv,
        total_jobs=len(jobs),
        skipped_existing=skipped_existing,
        succeeded=len(executed_rows),
        failed=len(errors),
        executed_rows=tuple(executed_rows),
        errors=tuple(errors),
        elapsed_s=time.perf_counter() - t_start,
        dry_run=dry_run,
    )

    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "results_csv": str(report.results_csv),
            "total_jobs": report.total_jobs,
            "skipped_existing": report.skipped_existing,
            "succeeded": report.succeeded,
            "failed": report.failed,
            "elapsed_s": report.elapsed_s,
            "dry_run": report.dry_run,
            "executed_run_ids": [row.run_id for row in report.executed_rows],
            "errors": [asdict(err) for err in report.errors],
        }
        summary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a resumable AnomalyInspect sweep over models, datasets, and categories."
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=None,
        help="Optional sweep specification YAML file.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to run (e.g. patchcore efficientad_s winclip).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=None,
        help="Optional base experiment YAMLs (matched by model.name).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=VALID_DATASETS,
        default=None,
        help="Datasets to sweep ('mvtec', 'visa').",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to run, or 'all' to expand dataset defaults.",
    )
    parser.add_argument(
        "--k-shots",
        nargs="+",
        default=None,
        help="Few-shot settings ('full', '0', '1', '5', '10').",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to sweep.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root directory.")
    parser.add_argument(
        "--imagenet-dir",
        type=Path,
        default=None,
        help="Imagenette directory override for EfficientAD-S.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Run metadata root.")
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
        help="Results CSV path used for both writing and resume detection.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None, help="Execution device.")
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Skip 10+100 latency/memory profiling after each job.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run conditions even if already recorded in results CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned/skipped counts without executing any runner.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first failed job.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum unfinished jobs to run in this invocation.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="Optional path to write JSON sweep summary.",
    )
    return parser


def _main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    spec = load_sweep_spec(args.sweep_config) if args.sweep_config is not None else None
    models: list[str] | None
    if args.models is not None:
        models = list(args.models)
    elif spec is not None:
        models = list(spec.models)
    elif args.configs is not None:
        models = None
    else:
        models = ["patchcore"]
    datasets = (
        args.datasets
        if args.datasets is not None
        else (list(spec.datasets) if spec is not None else None)
    )
    categories: Sequence[str] | Mapping[str, Sequence[str]] | None = (
        args.categories
        if args.categories is not None
        else (spec.categories if spec is not None else None)
    )
    k_shots: Sequence[int | str] | None = (
        args.k_shots if args.k_shots is not None else (spec.k_shots if spec is not None else None)
    )
    seeds = args.seeds if args.seeds is not None else (spec.seeds if spec is not None else None)
    shifts = spec.shifts if spec is not None else None
    data_dir = args.data_dir if args.data_dir is not None else (spec.data_dir if spec else None)
    imagenet_dir = (
        args.imagenet_dir
        if args.imagenet_dir is not None
        else (spec.imagenet_dir if spec is not None else None)
    )
    output_dir = (
        args.output_dir if args.output_dir is not None else (spec.output_dir if spec else None)
    )
    results_csv = (
        args.results_csv
        if args.results_csv is not None
        else Path(spec.results_csv if spec is not None else DEFAULT_RESULTS_PATH)
    )

    base_configs = resolve_base_configs(
        models=models,
        config_paths=args.configs,
        model_config_overrides=spec.model_configs if spec is not None else None,
    )
    jobs = build_sweep_jobs(
        base_configs,
        datasets=datasets,
        categories=categories,
        k_shots=k_shots,
        seeds=seeds,
        shifts=shifts,
        data_dir=data_dir,
        imagenet_dir=imagenet_dir,
        output_dir=output_dir,
        results_csv=results_csv,
        class_names=spec.class_names if spec is not None else None,
    )
    report = run_sweep(
        jobs,
        results_csv=results_csv,
        device=args.device,
        profile=not args.no_profile,
        force=args.force,
        dry_run=args.dry_run,
        fail_fast=args.fail_fast,
        max_jobs=args.max_jobs,
        summary_path=args.summary_path,
    )
    pending = max(0, report.total_jobs - report.skipped_existing - report.succeeded - report.failed)
    print(
        f"[sweep] total={report.total_jobs} skipped={report.skipped_existing} "
        f"pending={pending} "
        f"succeeded={report.succeeded} failed={report.failed} "
        f"elapsed={report.elapsed_s:.2f}s dry_run={report.dry_run} "
        f"csv={report.results_csv}"
    )
    for err in report.errors:
        print(
            f"[sweep:ERROR] job#{err.job_index} ({err.experiment_name}): "
            f"{err.error_type}: {err.message}",
            file=sys.stderr,
        )
    if report.failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    _main()
