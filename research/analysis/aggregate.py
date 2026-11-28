"""Pure CSV aggregation and Markdown/CSV table writers (``T-016``).

Every statistic is computed strictly from rows read via ``research.common.results.read_results``.
Missing metrics stay ``None`` (rendered as ``TBD`` in Markdown, empty string in CSV), never zero.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from research.common.results import ResultRow

ConditionKey = tuple[str, str, str, str, str, int, str, int, str, str, str, str]
GroupKey = tuple[str, str, str, str, str, int, str, str, str]
CategoryGroupKey = tuple[str, str, str, str, str, str, int, str, str, str]

_MERGEABLE_FLOAT_FIELDS: tuple[str, ...] = (
    "image_auroc",
    "pixel_auroc",
    "aupro",
    "f1_max_image",
    "f1_max_pixel",
    "ece",
    "risk_cov_area",
    "latency_ms_p50",
    "latency_ms_p95",
    "peak_mem_mb",
    "bank_size_mb",
)


@dataclass(frozen=True)
class MetricSummary:
    """Mean and population std over non-missing values."""

    mean: float
    std: float
    count: int


@dataclass(frozen=True)
class MacroSummaryRow:
    """Macro-averaged summary across categories for one model/condition."""

    model: str
    backbone: str
    dataset: str
    k_shot: str
    shift: str
    severity: int
    fusion: str
    fusion_signals: str
    threshold_type: str
    n_categories: int
    n_seeds: int
    image_auroc: MetricSummary | None
    pixel_auroc: MetricSummary | None
    aupro: MetricSummary | None
    f1_max_image: MetricSummary | None
    f1_max_pixel: MetricSummary | None
    ece: MetricSummary | None
    risk_cov_area: MetricSummary | None
    latency_ms_p50: MetricSummary | None
    latency_ms_p95: MetricSummary | None
    peak_mem_mb: MetricSummary | None
    bank_size_mb: MetricSummary | None


@dataclass(frozen=True)
class CategorySummaryRow:
    """Per-category mean/std across seeds for one model/condition."""

    model: str
    backbone: str
    dataset: str
    category: str
    k_shot: str
    shift: str
    severity: int
    fusion: str
    fusion_signals: str
    threshold_type: str
    n_seeds: int
    image_auroc: MetricSummary | None
    pixel_auroc: MetricSummary | None
    aupro: MetricSummary | None
    f1_max_image: MetricSummary | None
    f1_max_pixel: MetricSummary | None
    ece: MetricSummary | None
    risk_cov_area: MetricSummary | None
    latency_ms_p50: MetricSummary | None
    latency_ms_p95: MetricSummary | None
    peak_mem_mb: MetricSummary | None
    bank_size_mb: MetricSummary | None


@dataclass(frozen=True)
class ShiftDropRow:
    """Clean vs shifted metric comparison with relative degradation per ``docs/05`` §3.8."""

    model: str
    backbone: str
    dataset: str
    k_shot: str
    shift: str
    severity: int
    fusion: str
    fusion_signals: str
    threshold_type: str
    n_categories: int
    image_auroc_clean: float | None
    image_auroc_shifted: float | None
    image_auroc_rel_drop: float | None
    pixel_auroc_clean: float | None
    pixel_auroc_shifted: float | None
    pixel_auroc_rel_drop: float | None
    aupro_clean: float | None
    aupro_shifted: float | None
    aupro_rel_drop: float | None


def _condition_key(row: ResultRow) -> ConditionKey:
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
        row.device,
    )


def _group_key(row: ResultRow) -> GroupKey:
    return (
        row.model,
        row.backbone,
        row.dataset,
        str(row.k_shot),
        row.shift,
        int(row.severity),
        row.fusion,
        row.fusion_signals,
        row.threshold_type,
    )


def _category_group_key(row: ResultRow) -> CategoryGroupKey:
    return (
        row.model,
        row.backbone,
        row.dataset,
        row.category,
        str(row.k_shot),
        row.shift,
        int(row.severity),
        row.fusion,
        row.fusion_signals,
        row.threshold_type,
    )


def _k_shot_sort_key(k_shot: str) -> tuple[int, int, str]:
    if k_shot == "full":
        return (1, 0, "full")
    try:
        return (0, int(k_shot), k_shot)
    except ValueError:
        return (2, 0, k_shot)


def _summarize_values(values: Sequence[float | None]) -> MetricSummary | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return MetricSummary(mean=float(np.mean(arr)), std=float(np.std(arr)), count=len(clean))


def coalesce_rows(rows: Sequence[ResultRow]) -> list[ResultRow]:
    """Merge complementary rows sharing the exact condition key.

    For instance, a ``T-010`` metric row and a ``T-015`` ``profile_only`` row for the same
    ``(model, dataset, category, k_shot, seed, shift, severity, fusion, threshold)`` merge into
    one complete view, preserving the latest non-``None`` measurement per field.
    """
    ordered = sorted(rows, key=lambda r: (r.timestamp, r.run_id))
    merged: dict[ConditionKey, ResultRow] = {}
    for row in ordered:
        key = _condition_key(row)
        if key not in merged:
            merged[key] = row
            continue
        prev = merged[key]
        updates: dict[str, Any] = {}
        for field_name in _MERGEABLE_FLOAT_FIELDS:
            new_val = getattr(row, field_name)
            if new_val is not None:
                updates[field_name] = new_val
        note_parts = list(dict.fromkeys(p for p in (prev.notes, row.notes) if p))
        notes = "; ".join(note_parts)
        merged[key] = replace(
            row,
            image_auroc=updates.get("image_auroc", prev.image_auroc),
            pixel_auroc=updates.get("pixel_auroc", prev.pixel_auroc),
            aupro=updates.get("aupro", prev.aupro),
            f1_max_image=updates.get("f1_max_image", prev.f1_max_image),
            f1_max_pixel=updates.get("f1_max_pixel", prev.f1_max_pixel),
            ece=updates.get("ece", prev.ece),
            risk_cov_area=updates.get("risk_cov_area", prev.risk_cov_area),
            latency_ms_p50=updates.get("latency_ms_p50", prev.latency_ms_p50),
            latency_ms_p95=updates.get("latency_ms_p95", prev.latency_ms_p95),
            peak_mem_mb=updates.get("peak_mem_mb", prev.peak_mem_mb),
            bank_size_mb=updates.get("bank_size_mb", prev.bank_size_mb),
            notes=notes,
        )
    return list(merged.values())


def build_per_category_summary(rows: Sequence[ResultRow]) -> list[CategorySummaryRow]:
    """Compute per-category seed-averaged summaries from CSV rows."""
    coalesced = coalesce_rows(rows)
    grouped: dict[CategoryGroupKey, list[ResultRow]] = defaultdict(list)
    for row in coalesced:
        grouped[_category_group_key(row)].append(row)

    out: list[CategorySummaryRow] = []
    for key in sorted(
        grouped,
        key=lambda k: (k[0], k[1], k[2], _k_shot_sort_key(k[4]), k[5], k[6], k[3]),
    ):
        bucket = grouped[key]
        out.append(
            CategorySummaryRow(
                model=key[0],
                backbone=key[1],
                dataset=key[2],
                category=key[3],
                k_shot=key[4],
                shift=key[5],
                severity=key[6],
                fusion=key[7],
                fusion_signals=key[8],
                threshold_type=key[9],
                n_seeds=len({r.seed for r in bucket}),
                image_auroc=_summarize_values([r.image_auroc for r in bucket]),
                pixel_auroc=_summarize_values([r.pixel_auroc for r in bucket]),
                aupro=_summarize_values([r.aupro for r in bucket]),
                f1_max_image=_summarize_values([r.f1_max_image for r in bucket]),
                f1_max_pixel=_summarize_values([r.f1_max_pixel for r in bucket]),
                ece=_summarize_values([r.ece for r in bucket]),
                risk_cov_area=_summarize_values([r.risk_cov_area for r in bucket]),
                latency_ms_p50=_summarize_values([r.latency_ms_p50 for r in bucket]),
                latency_ms_p95=_summarize_values([r.latency_ms_p95 for r in bucket]),
                peak_mem_mb=_summarize_values([r.peak_mem_mb for r in bucket]),
                bank_size_mb=_summarize_values([r.bank_size_mb for r in bucket]),
            )
        )
    return out


def build_macro_summary(rows: Sequence[ResultRow]) -> list[MacroSummaryRow]:
    """Compute macro-average across categories (averaging seeds per category first)."""
    cat_rows = build_per_category_summary(rows)
    raw_coalesced = coalesce_rows(rows)
    seeds_by_group: dict[GroupKey, set[int]] = defaultdict(set)
    for r in raw_coalesced:
        seeds_by_group[_group_key(r)].add(int(r.seed))

    grouped: dict[GroupKey, list[CategorySummaryRow]] = defaultdict(list)
    for crow in cat_rows:
        gkey = (
            crow.model,
            crow.backbone,
            crow.dataset,
            crow.k_shot,
            crow.shift,
            crow.severity,
            crow.fusion,
            crow.fusion_signals,
            crow.threshold_type,
        )
        grouped[gkey].append(crow)

    def _macro(bucket: list[CategorySummaryRow], attr: str) -> MetricSummary | None:
        means = [getattr(item, attr).mean for item in bucket if getattr(item, attr) is not None]
        return _summarize_values(means)

    out: list[MacroSummaryRow] = []
    for key in sorted(
        grouped,
        key=lambda k: (k[0], k[1], k[2], _k_shot_sort_key(k[3]), k[4], k[5], k[6], k[7]),
    ):
        bucket = grouped[key]
        out.append(
            MacroSummaryRow(
                model=key[0],
                backbone=key[1],
                dataset=key[2],
                k_shot=key[3],
                shift=key[4],
                severity=key[5],
                fusion=key[6],
                fusion_signals=key[7],
                threshold_type=key[8],
                n_categories=len(bucket),
                n_seeds=len(seeds_by_group[key]),
                image_auroc=_macro(bucket, "image_auroc"),
                pixel_auroc=_macro(bucket, "pixel_auroc"),
                aupro=_macro(bucket, "aupro"),
                f1_max_image=_macro(bucket, "f1_max_image"),
                f1_max_pixel=_macro(bucket, "f1_max_pixel"),
                ece=_macro(bucket, "ece"),
                risk_cov_area=_macro(bucket, "risk_cov_area"),
                latency_ms_p50=_macro(bucket, "latency_ms_p50"),
                latency_ms_p95=_macro(bucket, "latency_ms_p95"),
                peak_mem_mb=_macro(bucket, "peak_mem_mb"),
                bank_size_mb=_macro(bucket, "bank_size_mb"),
            )
        )
    return out


def build_few_shot_summary(rows: Sequence[ResultRow]) -> list[MacroSummaryRow]:
    """Return clean-condition summaries ordered across ``k_shot`` levels."""
    clean_rows = [r for r in rows if r.shift == "none"]
    return build_macro_summary(clean_rows)


def _rel_drop(clean: float | None, shifted: float | None) -> float | None:
    if clean is None or shifted is None or clean == 0.0:
        return None
    return (clean - shifted) / clean


def build_shift_degradation(rows: Sequence[ResultRow]) -> list[ShiftDropRow]:
    """Pair shifted conditions with their matching clean baseline across shared categories."""
    cat_rows = build_per_category_summary(rows)
    clean_index: dict[tuple[str, str, str, str, str, str, str, str], CategorySummaryRow] = {}
    shifted_groups: dict[GroupKey, list[CategorySummaryRow]] = defaultdict(list)

    for crow in cat_rows:
        base_id = (
            crow.model,
            crow.backbone,
            crow.dataset,
            crow.category,
            crow.k_shot,
            crow.fusion,
            crow.fusion_signals,
            crow.threshold_type,
        )
        if crow.shift == "none":
            clean_index[base_id] = crow
        else:
            gkey = (
                crow.model,
                crow.backbone,
                crow.dataset,
                crow.k_shot,
                crow.shift,
                crow.severity,
                crow.fusion,
                crow.fusion_signals,
                crow.threshold_type,
            )
            shifted_groups[gkey].append(crow)

    out: list[ShiftDropRow] = []
    for key in sorted(
        shifted_groups,
        key=lambda k: (k[0], k[2], _k_shot_sort_key(k[3]), k[4], k[5]),
    ):
        bucket = shifted_groups[key]
        matched_pairs: list[tuple[CategorySummaryRow, CategorySummaryRow]] = []
        for s_item in bucket:
            base_id = (
                s_item.model,
                s_item.backbone,
                s_item.dataset,
                s_item.category,
                s_item.k_shot,
                s_item.fusion,
                s_item.fusion_signals,
                s_item.threshold_type,
            )
            if base_id in clean_index:
                matched_pairs.append((clean_index[base_id], s_item))

        if matched_pairs:
            c_img = _summarize_values(
                [c.image_auroc.mean if c.image_auroc else None for c, _ in matched_pairs]
            )
            s_img = _summarize_values(
                [s.image_auroc.mean if s.image_auroc else None for _, s in matched_pairs]
            )
            c_px = _summarize_values(
                [c.pixel_auroc.mean if c.pixel_auroc else None for c, _ in matched_pairs]
            )
            s_px = _summarize_values(
                [s.pixel_auroc.mean if s.pixel_auroc else None for _, s in matched_pairs]
            )
            c_pro = _summarize_values([c.aupro.mean if c.aupro else None for c, _ in matched_pairs])
            s_pro = _summarize_values([s.aupro.mean if s.aupro else None for _, s in matched_pairs])
            n_cats = len(matched_pairs)
        else:
            c_img = c_px = c_pro = None
            s_img = _summarize_values(
                [s.image_auroc.mean if s.image_auroc else None for s in bucket]
            )
            s_px = _summarize_values(
                [s.pixel_auroc.mean if s.pixel_auroc else None for s in bucket]
            )
            s_pro = _summarize_values([s.aupro.mean if s.aupro else None for s in bucket])
            n_cats = len(bucket)

        c_img_v = c_img.mean if c_img else None
        s_img_v = s_img.mean if s_img else None
        c_px_v = c_px.mean if c_px else None
        s_px_v = s_px.mean if s_px else None
        c_pro_v = c_pro.mean if c_pro else None
        s_pro_v = s_pro.mean if s_pro else None

        out.append(
            ShiftDropRow(
                model=key[0],
                backbone=key[1],
                dataset=key[2],
                k_shot=key[3],
                shift=key[4],
                severity=key[5],
                fusion=key[6],
                fusion_signals=key[7],
                threshold_type=key[8],
                n_categories=n_cats,
                image_auroc_clean=c_img_v,
                image_auroc_shifted=s_img_v,
                image_auroc_rel_drop=_rel_drop(c_img_v, s_img_v),
                pixel_auroc_clean=c_px_v,
                pixel_auroc_shifted=s_px_v,
                pixel_auroc_rel_drop=_rel_drop(c_px_v, s_px_v),
                aupro_clean=c_pro_v,
                aupro_shifted=s_pro_v,
                aupro_rel_drop=_rel_drop(c_pro_v, s_pro_v),
            )
        )
    return out


def _fmt_stat_md(stat: MetricSummary | None, *, decimals: int = 4, show_std: bool = True) -> str:
    if stat is None:
        return "TBD"
    if show_std and stat.count > 1:
        return f"{stat.mean:.{decimals}f} ± {stat.std:.{decimals}f}"
    return f"{stat.mean:.{decimals}f}"


def _fmt_float_md(val: float | None, *, decimals: int = 4) -> str:
    return "TBD" if val is None else f"{val:.{decimals}f}"


def _fmt_stat_csv(stat: MetricSummary | None) -> tuple[str, str]:
    if stat is None:
        return ("", "")
    return (f"{stat.mean:.6f}", f"{stat.std:.6f}")


def render_markdown_report(
    rows: Sequence[ResultRow],
    *,
    source_paths: Sequence[Path] = (),
) -> str:
    """Render reproducible Markdown summary tables solely from ``rows``."""
    macro = build_macro_summary(rows)
    per_cat = build_per_category_summary(rows)
    shifts = build_shift_degradation(rows)
    sources = ", ".join(f"`{p.as_posix()}`" for p in source_paths) or "`results/results.csv`"

    lines: list[str] = [
        "# AnomalyInspect Benchmark Report (Auto-Generated)",
        "",
        f"Generated strictly from CSV source(s): {sources} (`{len(rows)}` raw rows).",
        "Missing cells are marked `TBD`; F1-max metrics are labeled `(oracle)` per protocol.",
        "",
        "## 1. Macro-Averaged Summary (Mean ± Std Across Categories)",
        "",
    ]

    if not macro:
        lines.append("No benchmark rows recorded yet (`TBD`).")
    else:
        lines.extend(
            [
                "| Model | Backbone | Dataset | k | Shift | Fusion | Cats "
                "| Image AUROC | Pixel AUROC | AUPRO | F1-max Img (oracle) "
                "| F1-max Px (oracle) | Latency p50 (ms) | Peak Mem (MB) | Bank (MB) |",
                "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in macro:
            shift_str = "none" if m.shift == "none" else f"{m.shift} (s={m.severity})"
            fusion_str = m.fusion if not m.fusion_signals else f"{m.fusion} ({m.fusion_signals})"
            lines.append(
                "| "
                + " | ".join(
                    [
                        m.model,
                        m.backbone,
                        m.dataset,
                        m.k_shot,
                        shift_str,
                        fusion_str,
                        str(m.n_categories),
                        _fmt_stat_md(m.image_auroc),
                        _fmt_stat_md(m.pixel_auroc),
                        _fmt_stat_md(m.aupro),
                        _fmt_stat_md(m.f1_max_image),
                        _fmt_stat_md(m.f1_max_pixel),
                        _fmt_stat_md(m.latency_ms_p50, decimals=2),
                        _fmt_stat_md(m.peak_mem_mb, decimals=1),
                        _fmt_stat_md(m.bank_size_mb, decimals=2),
                    ]
                )
                + " |"
            )

    lines.extend(["", "## 2. Per-Category Results", ""])
    if not per_cat:
        lines.append("No per-category rows recorded yet (`TBD`).")
    else:
        lines.extend(
            [
                "| Model | Dataset | Category | k | Shift | Fusion | Seeds "
                "| Image AUROC | Pixel AUROC | AUPRO | F1-max Img (oracle) "
                "| F1-max Px (oracle) |",
                "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in per_cat:
            shift_str = "none" if c.shift == "none" else f"{c.shift} (s={c.severity})"
            lines.append(
                "| "
                + " | ".join(
                    [
                        c.model,
                        c.dataset,
                        c.category,
                        c.k_shot,
                        shift_str,
                        c.fusion,
                        str(c.n_seeds),
                        _fmt_stat_md(c.image_auroc),
                        _fmt_stat_md(c.pixel_auroc),
                        _fmt_stat_md(c.aupro),
                        _fmt_stat_md(c.f1_max_image),
                        _fmt_stat_md(c.f1_max_pixel),
                    ]
                )
                + " |"
            )

    if shifts:
        lines.extend(
            [
                "",
                "## 3. Distribution-Shift Relative Degradation",
                "",
                "| Model | Dataset | k | Corruption | Severity | Cats "
                "| Clean AUPRO | Shifted AUPRO | AUPRO Rel. Drop "
                "| Clean Img AUROC | Shifted Img AUROC | Img Rel. Drop |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in shifts:
            lines.append(
                "| "
                + " | ".join(
                    [
                        s.model,
                        s.dataset,
                        s.k_shot,
                        s.shift,
                        str(s.severity),
                        str(s.n_categories),
                        _fmt_float_md(s.aupro_clean),
                        _fmt_float_md(s.aupro_shifted),
                        _fmt_float_md(s.aupro_rel_drop),
                        _fmt_float_md(s.image_auroc_clean),
                        _fmt_float_md(s.image_auroc_shifted),
                        _fmt_float_md(s.image_auroc_rel_drop),
                    ]
                )
                + " |"
            )

    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_report_tables(
    rows: Sequence[ResultRow],
    tables_dir: str | Path,
    *,
    source_paths: Sequence[Path] = (),
) -> list[Path]:
    """Write Markdown summary plus CSV aggregation tables under ``tables_dir``."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    md_path = out_dir / "summary.md"
    md_path.write_text(
        render_markdown_report(rows, source_paths=source_paths),
        encoding="utf-8",
    )
    written.append(md_path)

    macro = build_macro_summary(rows)
    macro_fields = [
        "model",
        "backbone",
        "dataset",
        "k_shot",
        "shift",
        "severity",
        "fusion",
        "fusion_signals",
        "threshold_type",
        "n_categories",
        "n_seeds",
        "image_auroc_mean",
        "image_auroc_std",
        "pixel_auroc_mean",
        "pixel_auroc_std",
        "aupro_mean",
        "aupro_std",
        "f1_max_image_oracle_mean",
        "f1_max_image_oracle_std",
        "f1_max_pixel_oracle_mean",
        "f1_max_pixel_oracle_std",
        "ece_mean",
        "risk_cov_area_mean",
        "latency_ms_p50_mean",
        "latency_ms_p95_mean",
        "peak_mem_mb_mean",
        "bank_size_mb_mean",
    ]
    macro_dicts: list[dict[str, str]] = []
    for m in macro:
        img_m, img_s = _fmt_stat_csv(m.image_auroc)
        px_m, px_s = _fmt_stat_csv(m.pixel_auroc)
        pro_m, pro_s = _fmt_stat_csv(m.aupro)
        f1i_m, f1i_s = _fmt_stat_csv(m.f1_max_image)
        f1p_m, f1p_s = _fmt_stat_csv(m.f1_max_pixel)
        macro_dicts.append(
            {
                "model": m.model,
                "backbone": m.backbone,
                "dataset": m.dataset,
                "k_shot": m.k_shot,
                "shift": m.shift,
                "severity": str(m.severity),
                "fusion": m.fusion,
                "fusion_signals": m.fusion_signals,
                "threshold_type": m.threshold_type,
                "n_categories": str(m.n_categories),
                "n_seeds": str(m.n_seeds),
                "image_auroc_mean": img_m,
                "image_auroc_std": img_s,
                "pixel_auroc_mean": px_m,
                "pixel_auroc_std": px_s,
                "aupro_mean": pro_m,
                "aupro_std": pro_s,
                "f1_max_image_oracle_mean": f1i_m,
                "f1_max_image_oracle_std": f1i_s,
                "f1_max_pixel_oracle_mean": f1p_m,
                "f1_max_pixel_oracle_std": f1p_s,
                "ece_mean": _fmt_stat_csv(m.ece)[0],
                "risk_cov_area_mean": _fmt_stat_csv(m.risk_cov_area)[0],
                "latency_ms_p50_mean": _fmt_stat_csv(m.latency_ms_p50)[0],
                "latency_ms_p95_mean": _fmt_stat_csv(m.latency_ms_p95)[0],
                "peak_mem_mb_mean": _fmt_stat_csv(m.peak_mem_mb)[0],
                "bank_size_mb_mean": _fmt_stat_csv(m.bank_size_mb)[0],
            }
        )
    written.append(_write_csv(out_dir / "macro_summary.csv", macro_fields, macro_dicts))

    per_cat = build_per_category_summary(rows)
    cat_fields = [
        "model",
        "backbone",
        "dataset",
        "category",
        "k_shot",
        "shift",
        "severity",
        "fusion",
        "fusion_signals",
        "threshold_type",
        "n_seeds",
        "image_auroc_mean",
        "pixel_auroc_mean",
        "aupro_mean",
        "f1_max_image_oracle_mean",
        "f1_max_pixel_oracle_mean",
        "latency_ms_p50_mean",
        "peak_mem_mb_mean",
        "bank_size_mb_mean",
    ]
    cat_dicts = [
        {
            "model": c.model,
            "backbone": c.backbone,
            "dataset": c.dataset,
            "category": c.category,
            "k_shot": c.k_shot,
            "shift": c.shift,
            "severity": str(c.severity),
            "fusion": c.fusion,
            "fusion_signals": c.fusion_signals,
            "threshold_type": c.threshold_type,
            "n_seeds": str(c.n_seeds),
            "image_auroc_mean": _fmt_stat_csv(c.image_auroc)[0],
            "pixel_auroc_mean": _fmt_stat_csv(c.pixel_auroc)[0],
            "aupro_mean": _fmt_stat_csv(c.aupro)[0],
            "f1_max_image_oracle_mean": _fmt_stat_csv(c.f1_max_image)[0],
            "f1_max_pixel_oracle_mean": _fmt_stat_csv(c.f1_max_pixel)[0],
            "latency_ms_p50_mean": _fmt_stat_csv(c.latency_ms_p50)[0],
            "peak_mem_mb_mean": _fmt_stat_csv(c.peak_mem_mb)[0],
            "bank_size_mb_mean": _fmt_stat_csv(c.bank_size_mb)[0],
        }
        for c in per_cat
    ]
    written.append(_write_csv(out_dir / "per_category.csv", cat_fields, cat_dicts))

    shifts = build_shift_degradation(rows)
    shift_fields = [
        "model",
        "backbone",
        "dataset",
        "k_shot",
        "shift",
        "severity",
        "fusion",
        "fusion_signals",
        "threshold_type",
        "n_categories",
        "image_auroc_clean",
        "image_auroc_shifted",
        "image_auroc_rel_drop",
        "pixel_auroc_clean",
        "pixel_auroc_shifted",
        "pixel_auroc_rel_drop",
        "aupro_clean",
        "aupro_shifted",
        "aupro_rel_drop",
    ]
    shift_dicts = [
        {
            "model": s.model,
            "backbone": s.backbone,
            "dataset": s.dataset,
            "k_shot": s.k_shot,
            "shift": s.shift,
            "severity": str(s.severity),
            "fusion": s.fusion,
            "fusion_signals": s.fusion_signals,
            "threshold_type": s.threshold_type,
            "n_categories": str(s.n_categories),
            "image_auroc_clean": (
                "" if s.image_auroc_clean is None else f"{s.image_auroc_clean:.6f}"
            ),
            "image_auroc_shifted": (
                "" if s.image_auroc_shifted is None else f"{s.image_auroc_shifted:.6f}"
            ),
            "image_auroc_rel_drop": (
                "" if s.image_auroc_rel_drop is None else f"{s.image_auroc_rel_drop:.6f}"
            ),
            "pixel_auroc_clean": (
                "" if s.pixel_auroc_clean is None else f"{s.pixel_auroc_clean:.6f}"
            ),
            "pixel_auroc_shifted": (
                "" if s.pixel_auroc_shifted is None else f"{s.pixel_auroc_shifted:.6f}"
            ),
            "pixel_auroc_rel_drop": (
                "" if s.pixel_auroc_rel_drop is None else f"{s.pixel_auroc_rel_drop:.6f}"
            ),
            "aupro_clean": "" if s.aupro_clean is None else f"{s.aupro_clean:.6f}",
            "aupro_shifted": "" if s.aupro_shifted is None else f"{s.aupro_shifted:.6f}",
            "aupro_rel_drop": "" if s.aupro_rel_drop is None else f"{s.aupro_rel_drop:.6f}",
        }
        for s in shifts
    ]
    written.append(_write_csv(out_dir / "shift_degradation.csv", shift_fields, shift_dicts))

    return written
