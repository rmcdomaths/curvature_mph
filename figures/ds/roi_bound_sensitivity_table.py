"""LaTeX table of one-bound-at-a-time ROI sensitivity for the manuscript.

Reads ``single_bound_summary.csv`` written by
``scripts.ds.compute_roi_bound_sensitivity`` and writes a REVTeX
``ruledtabular`` table. Values are rounded for display only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR, DS_ROI_BOUND_SENSITIVITY_ROOT
from scripts.ds.compute_roi_bound_sensitivity import ROI_BOUND_SENSITIVITY_ANALYSIS_NAME

BOUND_ORDER = ("min_curvature", "max_curvature", "min_dist", "max_dist")
BOUND_LATEX = {
    "min_dist": r"$r_{\min}$",
    "max_dist": r"$r_{\max}$",
    "min_curvature": r"$c_{\min}$",
    "max_curvature": r"$c_{\max}$",
}
TABLE_LABEL = "tab:roi-bound-sensitivity"
CAPTION = (
    r"Largest dataset-wide relative $L^1$ distance (\%) between the "
    r"Hilbert-count survival curves of a shifted ROI and the reference ROI, "
    r"pooled over the 28 large dendrites, when one bound is shifted by at most "
    r"$\pm h$ and the other bounds are fixed."
)


def _half_width(value: float, bound: str) -> str:
    return f"{value:g}" if "curvature" in bound else f"{value:.3f}".rstrip("0")


def roi_bound_sensitivity_latex(single_bound: pd.DataFrame) -> str:
    """Return the LaTeX source of the single-bound sensitivity table.

    One two-column block per bound, side by side: the half-width h and the
    largest pooled relative L1 distance (percent) over offsets with |offset| <= h.
    """
    blocks = []
    for bound in BOUND_ORDER:
        rows = single_bound[single_bound.bound == bound].sort_values("max_abs_offset")
        if rows.empty:
            raise ValueError(f"No single-bound rows for {bound}")
        blocks.append([
            (_half_width(row.max_abs_offset, bound),
             f"{100.0 * row.max_pooled_relative_l1_distance:.1f}")
            for row in rows.itertuples()
        ])
    if len({len(block) for block in blocks}) != 1:
        raise ValueError("Every bound must have the same number of ranges")

    lines = [
        r"\begin{table}",
        rf"\caption{{\label{{{TABLE_LABEL}}}{CAPTION}}}",
        r"\begin{ruledtabular}",
        r"\begin{tabular}{" + "".join(["rr"] * len(BOUND_ORDER)) + "}",
        " & ".join(rf"\multicolumn{{2}}{{c}}{{{BOUND_LATEX[bound]}}}" for bound in BOUND_ORDER) + r" \\",
        "".join(rf"\cline{{{2 * i + 1}-{2 * i + 2}}}" for i in range(len(BOUND_ORDER))),
        " & ".join([r"$\pm h$ & \%"] * len(BOUND_ORDER)) + r" \\",
        r"\hline",
    ]
    for cells in zip(*blocks):
        lines.append(" & ".join(f"{h} & {value}" for h, value in cells) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", ""]
    return "\n".join(lines)


def generate_roi_bound_sensitivity_table(
    *,
    analysis_dir: str | Path = DS_ROI_BOUND_SENSITIVITY_ROOT / ROI_BOUND_SENSITIVITY_ANALYSIS_NAME,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
) -> Path:
    """Write the LaTeX table and return its path."""
    single_bound = pd.read_csv(Path(analysis_dir) / "single_bound_summary.csv")
    output_dir = Path(publication_save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "roi_bound_sensitivity_single_bound_table.tex"
    path.write_text(roi_bound_sensitivity_latex(single_bound), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"Saved LaTeX table: {generate_roi_bound_sensitivity_table()}")
