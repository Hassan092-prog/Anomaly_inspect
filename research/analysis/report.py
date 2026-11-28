"""CLI entrypoint for regenerating tables and figures from CSVs only (``make report``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from research.analysis.aggregate import write_report_tables
from research.analysis.plots import generate_report_figures
from research.common.results import DEFAULT_RESULTS_PATH, ResultRow, read_results

DEFAULT_TABLES_DIR = Path("results/tables")
DEFAULT_FIGURES_DIR = Path("docs/figures")


@dataclass(frozen=True)
class ReportArtifacts:
    """Paths created by ``generate_report`` along with loaded row count."""

    source_csvs: tuple[Path, ...]
    raw_row_count: int
    table_paths: tuple[Path, ...]
    figure_paths: tuple[Path, ...]


def generate_report(
    csv_paths: Sequence[str | Path] = (DEFAULT_RESULTS_PATH,),
    *,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    include_plots: bool = True,
) -> ReportArtifacts:
    """Load results strictly from CSV files and regenerate tables and plots."""
    resolved_paths = tuple(Path(p) for p in csv_paths)
    rows: list[ResultRow] = []
    for path in resolved_paths:
        rows.extend(read_results(path))

    table_paths = tuple(write_report_tables(rows, tables_dir, source_paths=resolved_paths))
    figure_paths = tuple(generate_report_figures(rows, figures_dir)) if include_plots else ()
    return ReportArtifacts(
        source_csvs=resolved_paths,
        raw_row_count=len(rows),
        table_paths=table_paths,
        figure_paths=figure_paths,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate AnomalyInspect benchmark tables and figures from CSVs only."
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        type=Path,
        default=[DEFAULT_RESULTS_PATH],
        help="One or more results CSV files matching docs/05 schema.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help="Output directory for generated Markdown/CSV summary tables.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for generated PNG figures.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG plots and write Markdown/CSV tables only.",
    )
    return parser


def _main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    artifacts = generate_report(
        args.csv,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        include_plots=not args.no_plots,
    )
    print(
        f"[report] rows={artifacts.raw_row_count} "
        f"tables={len(artifacts.table_paths)} figures={len(artifacts.figure_paths)} "
        f"tables_dir={args.tables_dir} figures_dir={args.figures_dir}"
    )


if __name__ == "__main__":
    _main()
