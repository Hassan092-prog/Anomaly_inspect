"""Headless matplotlib figure generators driven purely by CSV summaries (``T-016``)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.analysis.aggregate import (
    CategorySummaryRow,
    MacroSummaryRow,
    build_few_shot_summary,
    build_macro_summary,
    build_per_category_summary,
    build_shift_degradation,
)
from research.common.results import ResultRow


def _label_macro(row: MacroSummaryRow) -> str:
    base = f"{row.model}\n({row.dataset}, k={row.k_shot})"
    if row.fusion != "none":
        base = f"{base}\n[{row.fusion}]"
    return base


def _k_sort_numeric(k_str: str) -> float:
    return 1e6 if k_str == "full" else float(int(k_str))


def _save_baseline_macro_chart(macro: Sequence[MacroSummaryRow], out_path: Path) -> Path | None:
    clean = [m for m in macro if m.shift == "none" and m.image_auroc is not None]
    if not clean:
        return None

    labels = [_label_macro(m) for m in clean]
    x = np.arange(len(labels), dtype=np.float64)
    width = 0.26

    metrics = [
        ("Image AUROC", [m.image_auroc.mean if m.image_auroc else np.nan for m in clean]),
        ("Pixel AUROC", [m.pixel_auroc.mean if m.pixel_auroc else np.nan for m in clean]),
        ("AUPRO", [m.aupro.mean if m.aupro else np.nan for m in clean]),
    ]

    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.8), 4.5), dpi=150)
    for offset, (title, vals) in zip((-width, 0.0, width), metrics, strict=True):
        arr = np.asarray(vals, dtype=np.float64)
        missing = np.isnan(arr)
        ax.bar(x + offset, np.where(missing, 0.0, arr), width=width, label=title)
        for xi, is_missing in zip(x + offset, missing, strict=True):
            if is_missing:
                ax.text(float(xi), 0.03, "n/a", ha="center", va="bottom", fontsize=7)

    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Clean Baseline Macro Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        loc="upper right" if len(labels) > 1 else "best",
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_per_category_aupro_chart(
    per_cat: Sequence[CategorySummaryRow], out_path: Path
) -> Path | None:
    clean = [c for c in per_cat if c.shift == "none" and c.fusion == "none" and c.aupro is not None]
    if not clean:
        return None

    categories = sorted({f"{c.dataset}/{c.category}" for c in clean})
    series_keys = sorted({(c.model, c.k_shot) for c in clean})
    lookup = {
        (f"{c.dataset}/{c.category}", c.model, c.k_shot): c.aupro.mean for c in clean if c.aupro
    }

    x = np.arange(len(categories), dtype=np.float64)
    width = 0.8 / max(1, len(series_keys))
    fig, ax = plt.subplots(figsize=(max(6.5, len(categories) * 0.85), 4.5), dpi=150)
    for idx, (model_name, k_shot) in enumerate(series_keys):
        vals = [lookup.get((cat, model_name, k_shot), 0.0) for cat in categories]
        shift_x = (idx - (len(series_keys) - 1) / 2.0) * width
        ax.bar(x + shift_x, vals, width=width, label=f"{model_name} (k={k_shot})")

    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("AUPRO (FPR <= 0.3)")
    ax.set_title("Per-Category AUPRO (Clean)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_efficiency_chart(macro: Sequence[MacroSummaryRow], out_path: Path) -> Path | None:
    with_latency = [m for m in macro if m.latency_ms_p50 is not None]
    aupro_eligible = [m for m in with_latency if m.aupro is not None]
    if aupro_eligible:
        eligible = aupro_eligible
        use_aupro = True
        y_label = "Macro AUPRO (FPR <= 0.3)"
    else:
        eligible = [m for m in with_latency if m.image_auroc is not None]
        use_aupro = False
        y_label = "Macro Image AUROC"
    if not eligible:
        return None

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    for m in eligible:
        assert m.latency_ms_p50 is not None
        metric = m.aupro if use_aupro else m.image_auroc
        assert metric is not None
        y = metric.mean
        size = max(60.0, (m.bank_size_mb.mean if m.bank_size_mb else 10.0) * 1.5)
        ax.scatter([m.latency_ms_p50.mean], [y], s=min(size, 600.0), alpha=0.8)
        ax.annotate(
            f"{m.model} ({m.dataset}, k={m.k_shot})",
            (m.latency_ms_p50.mean, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Latency p50 (ms)")
    ax.set_ylabel(y_label)
    ax.set_title("Efficiency vs Detection/Localization")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_few_shot_chart(
    rows: Sequence[ResultRow],
    per_cat: Sequence[CategorySummaryRow],
    out_path: Path,
) -> Path | None:
    fs = build_few_shot_summary(rows)
    by_series: dict[tuple[str, str, str, str, str, str], list[MacroSummaryRow]] = defaultdict(list)
    for item in fs:
        if item.aupro is not None:
            by_series[
                (
                    item.model,
                    item.backbone,
                    item.dataset,
                    item.fusion,
                    item.fusion_signals,
                    item.threshold_type,
                )
            ].append(item)

    plottable = {k: v for k, v in by_series.items() if len({m.k_shot for m in v}) >= 2}
    if not plottable:
        return None

    # Seed std fallback when only 1 category is present across multiple seeds.
    seed_stds: dict[tuple[str, str, str, str, str, str, str], float] = {}
    for c in per_cat:
        if c.shift == "none" and c.aupro is not None:
            seed_stds[
                (
                    c.model,
                    c.backbone,
                    c.dataset,
                    c.k_shot,
                    c.fusion,
                    c.fusion_signals,
                    c.threshold_type,
                )
            ] = c.aupro.std

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    all_k_labels: dict[float, str] = {
        _k_sort_numeric(item.k_shot): item.k_shot
        for series in plottable.values()
        for item in series
    }
    sorted_vals = sorted(all_k_labels)
    pos_map = {val: float(idx) for idx, val in enumerate(sorted_vals)}

    for (model_name, _backbone, dataset, fusion, signals, _thresh), series in sorted(
        plottable.items()
    ):
        ordered = sorted(series, key=lambda m: _k_sort_numeric(m.k_shot))
        xs = [pos_map[_k_sort_numeric(m.k_shot)] for m in ordered]
        ys = [m.aupro.mean for m in ordered if m.aupro is not None]
        errs = [
            (
                seed_stds.get(
                    (
                        m.model,
                        m.backbone,
                        m.dataset,
                        m.k_shot,
                        m.fusion,
                        m.fusion_signals,
                        m.threshold_type,
                    ),
                    0.0,
                )
                if m.n_categories == 1 and m.n_seeds > 1
                else m.aupro.std
            )
            for m in ordered
            if m.aupro is not None
        ]
        label = (
            f"{model_name} ({dataset})"
            if fusion == "none"
            else (
                f"{model_name}+{fusion}[{signals}] ({dataset})"
                if signals
                else f"{model_name}+{fusion} ({dataset})"
            )
        )
        ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label=label)

    ax.set_xticks([float(i) for i in range(len(sorted_vals))])
    ax.set_xticklabels([all_k_labels[v] for v in sorted_vals])
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Few-shot k")
    ax.set_ylabel("Macro AUPRO")
    ax.set_title("Few-Shot Scaling Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_shift_chart(rows: Sequence[ResultRow], out_path: Path) -> Path | None:
    shifts = [s for s in build_shift_degradation(rows) if s.aupro_shifted is not None]
    if not shifts:
        return None

    by_series: dict[
        tuple[str, str, str, str, str, str, str, str],
        list[tuple[int, float]],
    ] = defaultdict(list)
    clean_anchors: dict[tuple[str, str, str, str, str, str, str, str], float] = {}
    for item in shifts:
        assert item.aupro_shifted is not None
        skey = (
            item.model,
            item.backbone,
            item.dataset,
            item.k_shot,
            item.shift,
            item.fusion,
            item.fusion_signals,
            item.threshold_type,
        )
        by_series[skey].append((item.severity, item.aupro_shifted))
        if item.aupro_clean is not None:
            clean_anchors[skey] = item.aupro_clean

    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=150)
    for skey, pts in sorted(by_series.items()):
        model_name, _backbone, dataset, k_shot, corruption, fusion, signals, _thresh = skey
        merged_pts = list(pts)
        if skey in clean_anchors:
            merged_pts.append((0, clean_anchors[skey]))
        ordered = sorted(merged_pts, key=lambda p: p[0])
        xs = [p[0] for p in ordered]
        ys = [p[1] for p in ordered]
        tag = f"{model_name} ({dataset}, k={k_shot}, {corruption})"
        if fusion != "none":
            tag = f"{tag} [{fusion}:{signals}]" if signals else f"{tag} [{fusion}]"
        ax.plot(xs, ys, marker="o", label=tag)

    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Corruption Severity (0 = clean)")
    ax.set_ylabel("Macro AUPRO")
    ax.set_title("Distribution-Shift Robustness")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_report_figures(
    rows: Sequence[ResultRow],
    figures_dir: str | Path,
) -> list[Path]:
    """Generate applicable PNG plots strictly from ``rows`` into ``figures_dir``."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []

    macro = build_macro_summary(rows)
    per_cat = build_per_category_summary(rows)

    candidates = [
        _save_baseline_macro_chart(macro, out_dir / "baseline_macro_comparison.png"),
        _save_per_category_aupro_chart(per_cat, out_dir / "per_category_aupro.png"),
        _save_efficiency_chart(macro, out_dir / "efficiency_vs_aupro.png"),
        _save_few_shot_chart(rows, per_cat, out_dir / "few_shot_curves.png"),
        _save_shift_chart(rows, out_dir / "shift_degradation.png"),
    ]
    return [path for path in candidates if path is not None]
