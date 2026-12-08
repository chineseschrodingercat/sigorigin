"""Plot the 12 available patient trajectories and the 11-patient analysis medians."""
import argparse
from pathlib import Path
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--proof", type=Path, default=Path(tempfile.gettempdir()) / "crc_adjacent_proof.pdf")
args = parser.parse_args()

mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial", "font.size": 7})
counts = pd.read_csv(HERE / "crc_adjacent_by_tissue.tsv", sep="\t")
paired = pd.read_csv(HERE / "crc_adjacent_comparators.tsv", sep="\t")
eligible = paired.query("denominator == 'all' and panel == 'NeutIFN15'").patient
assert len(eligible) == 11
pattern = 100 * counts.pivot(index="patient", columns="tissue", values="fraction")[["blood", "normal", "tumor"]]
assert pattern.shape == (12, 3) and pattern.gt(0).all().all()

fig, ax = plt.subplots(figsize=(89 / 25.4, 65 / 25.4))
fig.subplots_adjust(left=0.24, right=0.96, bottom=0.15, top=0.95)
excluded = pattern.loc[~pattern.index.isin(eligible)]
main = pattern.loc[eligible]
outside_lines = ax.plot(range(3), excluded.T, color="#848B94", linestyle="--", marker="o", markersize=2.7,
                        markerfacecolor="white", markeredgewidth=0.65, zorder=1)
main_lines = ax.plot(range(3), main.T, color="#B0BAC5", marker="o", markersize=2.5,
                     markerfacecolor="#537591", markeredgewidth=0, zorder=2)
for trajectory in [*outside_lines, *main_lines]:
    trajectory.set_linewidth(0.65)
for position, median in enumerate(main.median()):
    ax.hlines(median, position - 0.15, position + 0.15, color="#184867", linewidth=1.7, zorder=3)
ax.set(xlim=(-0.35, 2.35), ylim=(0.006, 115), yscale="log")
ax.set_xticks([0, 1, 2], ["Blood", "Adjacent mucosa", "Tumor"])
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda number, _: f"{number:g}"))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylabel("Neutrophil share of captured\nNeutIFN-15 transcripts (%)", fontweight="bold")
fig.canvas.draw()
fig.savefig(HERE / "crc_adjacent.svg")
fig.savefig(HERE / "crc_adjacent.png", dpi=600)
fig.savefig(args.proof)
