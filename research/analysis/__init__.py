"""CSV-only aggregation and plotting scripts for AnomalyInspect benchmarks (``T-016``)."""

from research.analysis.aggregate import (
    CategorySummaryRow,
    MacroSummaryRow,
    MetricSummary,
    ShiftDropRow,
    build_few_shot_summary,
    build_macro_summary,
    build_per_category_summary,
    build_shift_degradation,
    coalesce_rows,
    render_markdown_report,
    write_report_tables,
)
from research.analysis.plots import generate_report_figures

__all__ = [
    "CategorySummaryRow",
    "MacroSummaryRow",
    "MetricSummary",
    "ShiftDropRow",
    "build_few_shot_summary",
    "build_macro_summary",
    "build_per_category_summary",
    "build_shift_degradation",
    "coalesce_rows",
    "generate_report_figures",
    "render_markdown_report",
    "write_report_tables",
]
