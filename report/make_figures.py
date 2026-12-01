"""Draw the report's two data figures from saved results. No model is run.

    python report/make_figures.py      (from the repository root, after `make weights`)

paired_differences.pdf reads the paired comparisons in docs/records/. trust.pdf is the figure of
the trust analysis (src/glaucoma_project/family3_fusion_measurement/trust.py), saved as a PDF.
The overview diagram (Fig. 1) is drawn in LaTeX in figures/overview.tex.
"""
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from glaucoma_project.family3_fusion_measurement import trust

REPORT = Path(__file__).resolve().parent
RECORDS = REPORT.parent / "docs" / "records"
CHAKSU, PAPILA = "#196184", "#bd5e23"

# label, file, column names of (difference, lower, upper), row filter
COMPARISONS = [
    ("ratio_inputs: photo + ratios minus photo", "ratio_inputs/primary.csv",
     ("difference", "ci_low", "ci_high"), None),
    ("efficientnet minus resnet_reference", "anatomy_cnn/efficientnet_test/paired_auroc_differences.csv",
     ("estimate", "lower_95", "upper_95"), "efficientnet minus resnet_reference"),
    ("robust_segmentation minus measurement_baseline", "robust_segmentation/comparison.csv",
     ("difference", "ci_low", "ci_high"), None),
]


def paired_rows():
    rows = []
    for label, file, (value, low, high), keep in COMPARISONS:
        table = pd.read_csv(RECORDS / file)
        if keep:
            table = table[table.comparison == keep]
        for _, row in table.iterrows():
            test_set = row.get("partition", row.get("split"))
            name = "CHAKSU test" if test_set == "in_domain_test" else "PAPILA"
            rows.append((f"{label}\n{name}", row[value], row[low], row[high], name))
    return rows


def paired_figure():
    rows = paired_rows()
    fig = Figure(figsize=(6.2, 3.0))
    ax = fig.subplots()
    for i, (label, value, low, high, name) in enumerate(rows):
        y = len(rows) - i - 1
        colour = CHAKSU if name == "CHAKSU test" else PAPILA
        ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt="o", color=colour, capsize=3, markersize=4)
        ax.text(0.165, y, f"{value:+.3f} [{low:+.3f}, {high:+.3f}]", va="center", fontsize=7.5)
    ax.axvline(0, color="0.45", linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows][::-1], fontsize=7)
    ax.set(xlim=(-0.105, 0.33), xticks=[-0.1, 0, 0.1], xlabel="Paired AUROC difference (95% CI)",
           ylim=(-0.6, len(rows) - 0.4))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def trust_figure():
    results = trust.load_results()
    reliability = pd.read_csv(RECORDS / "trust" / "reliability.csv")
    fig = trust.figure(results, reliability, trust.frozen_threshold())
    shrink_to_page(fig)
    return fig


def shrink_to_page(fig, size=(4.8, 1.65)):
    """Redraw a wide figure at the page's text width (inches), so its text is printed at the size set here."""
    fig.set_size_inches(*size)
    for ax in fig.axes:
        ax.title.set_fontsize(7)
        ax.xaxis.label.set_fontsize(6.5)
        ax.yaxis.label.set_fontsize(6.5)
        ax.tick_params(labelsize=6)
        for text in ax.texts + list(ax.get_legend().get_texts()):
            text.set_fontsize(5.5)
        for line in ax.lines:
            line.set_markersize(3)
            line.set_linewidth(1)
    fig.axes[0].legend(loc="lower right", fontsize=5.5)  # clear of both curves
    fig.tight_layout(pad=0.3)


if __name__ == "__main__":
    (REPORT / "figures").mkdir(exist_ok=True)
    paired_figure().savefig(REPORT / "figures" / "paired_differences.pdf")
    trust_figure().savefig(REPORT / "figures" / "trust.pdf")
    print("Wrote figures/paired_differences.pdf and figures/trust.pdf")
