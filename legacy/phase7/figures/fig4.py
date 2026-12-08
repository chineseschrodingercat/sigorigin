"""Render the organoid perturbation and pathway sensitivity figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from figure_style import COLORS, ROOT, label, save, style


style()
mechanism = ROOT / "phase3" / "mechanism"
source = ROOT / "phase7" / "source_data"
rna = pd.read_csv(mechanism / "rna_paired_effects.tsv", sep="\t").query("scale != 'TPM'").copy()
protein = pd.read_csv(mechanism / "crc_matched_rna_protein.tsv", sep="\t")
jak = pd.read_csv(ROOT / "phase2" / "epithelial" / "melanoma_pathway_paired.tsv", sep="\t")
phenotype = pd.read_csv(mechanism / "crc_tissue_and_organoid_phenotypes.tsv", sep="\t")


def paired_response(ax, data, title, ylabel, y_max, panel):
    for _, row in data.sort_values("model").iterrows():
        ax.plot([0, 1], [row.baseline, row.stimulated], color=COLORS["gray"], lw=.85, zorder=1)
        ax.scatter([0, 1], [row.baseline, row.stimulated], color=[COLORS["control"], COLORS["treatment"]],
                   s=26, edgecolor="black", linewidth=.35, zorder=2)
    ax.set(xlim=(-.28, 1.28), ylim=(0, y_max), ylabel=ylabel,
           xticks=[0, 1], xticklabels=["Control", "IFN-γ"])
    ax.set_title(title)
    label(ax, panel, x=-.23)


fixed = rna[rna.panel == "NeutIFN15"]
assert fixed.groupby("study").size().sort_values().to_list() == [2, 4]
assert (fixed.change > 0).all() and (fixed.n_genes == 15).all()
fixed.to_csv(source / "Figure_4a_b_organoid_RNA.tsv", sep="\t", index=False)

genes = list(protein.loc[protein.model == "CRC01", "gene"])
matrix = protein.pivot(index="model", columns="gene", values="protein_log2FC").reindex(columns=genes)
assert matrix.shape == (3, 12) and matrix.notna().all().all()
protein.to_csv(source / "Figure_4c_organoid_proteins.tsv", sep="\t", index=False)
scale = np.ceil(np.abs(matrix.values).max())
cmap = LinearSegmentedColormap.from_list("direction", ["#4B6E9B", "#F8F8F6", "#A04433"])

fig = plt.figure(figsize=(178 / 25.4, 84 / 25.4))
grid = fig.add_gridspec(1, 3, left=.105, right=.972, bottom=.37, top=.83,
                        width_ratios=[1, 1, 1.7], wspace=.66)
ax_a, ax_b, ax_c = [fig.add_subplot(grid[0, idx]) for idx in range(3)]
paired_response(ax_a, fixed[fixed.study.str.startswith("Colorectal")], "Colorectal organoids",
                "15-gene score\nMean log$_2$(1 + expression)", 12, "a")
paired_response(ax_b, fixed[fixed.study.str.startswith("Lung")], "Lung squamous organoids",
                "15-gene score\nMean log$_2$(1 + CPM)", 8, "b")
tiles = ax_c.pcolormesh(matrix.values, edgecolors="white", linewidth=.55,
                        norm=TwoSlopeNorm(0, -scale, scale), cmap=cmap)
ax_c.set(xticks=np.arange(len(genes)) + .5, xticklabels=genes,
         yticks=np.arange(len(matrix)) + .5, yticklabels=matrix.index)
ax_c.tick_params(axis="x", labelrotation=90, length=0)
ax_c.tick_params(axis="y", length=0)
ax_c.invert_yaxis()
ax_c.set_title("Colorectal organoid proteins")
label(ax_c, "c", x=-.14)
position = ax_c.get_position()
cax = fig.add_axes([position.x0, .14, position.width, .035])
color = fig.colorbar(tiles, cax=cax, orientation="horizontal",
                     ticks=[-int(scale), 0, int(scale)], extend="neither")
color.set_label("log$_2$ protein fold change")
color.outline.set_linewidth(.6)
save(fig, "Figure_4")
if "--proof" in sys.argv:
    fig.savefig(ROOT / "phase7" / "qa" / "Figure_4_proof.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(178 / 25.4, 69 / 25.4))
fig.subplots_adjust(left=.10, right=.975, bottom=.30, top=.82, wspace=.64)
ax_a, ax_b, ax_c = axes

comparison = rna[rna.panel.isin(["Alpha88", "IFNg6"])].copy()
comparison.to_csv(source / "Supplementary_Figure_4a_comparator_RNA.tsv", sep="\t", index=False)
for model, values in comparison.groupby("model"):
    lookup = values.set_index("panel").change
    x = [0, 1] if model.startswith("CRC") else [2.6, 3.6]
    tone = COLORS["blood"] if model.startswith("CRC") else COLORS["tumor"]
    ys = [lookup["Alpha88"], lookup["IFNg6"]]
    ax_a.plot(x, ys, lw=.7, color=tone, alpha=.65)
    ax_a.scatter(x, ys, s=18, color=tone, edgecolor="black", linewidth=.25)
ax_a.set(xlim=(-.45, 4.05), ylim=(-.3, 9), xticks=[0, 1, 2.6, 3.6],
         xticklabels=["IFN-α", "IFN-γ", "IFN-α", "IFN-γ"], ylabel="Change in comparator score")
ax_a.axhline(0, color=COLORS["line"], lw=.65, zorder=0)
for position, name in [(.5, "Colorectal"), (3.1, "Lung")]:
    ax_a.text(position, -0.19, name, transform=ax_a.get_xaxis_transform(), ha="center", va="top")
ax_a.set_title("Organoid RNA")
label(ax_a, "a", x=-.22)

genotypes = ["JAK1 KO", "JAK2 KO", "B2M KO"]
parents = jak.drop_duplicates("line").set_index("line").NeutIFN15_delta_parent
for line, delta in parents.items():
    vals = [delta] + [next(iter(jak.loc[(jak.line == line) & (jak.genotype == tag),
                                        "NeutIFN15_delta_derivative"]), np.nan) for tag in genotypes]
    ax_b.plot(np.arange(4), vals, color=COLORS["line"], lw=.75)
    ax_b.scatter(np.arange(4), vals, color=[COLORS["treatment"], COLORS["myeloid"],
                                           COLORS["myeloid"], COLORS["gray"]],
                 s=20, edgecolor="black", linewidth=.3, zorder=3)
ax_b.set(xticks=np.arange(4), xticklabels=["Parent", "JAK1", "JAK2", "B2M"], xlim=(-.36, 3.36),
         ylim=(-.4, 3.75), ylabel="Change in 15-gene score")
ax_b.tick_params(axis="x", labelrotation=30)
ax_b.axhline(0, color=COLORS["line"], lw=.65, zorder=0)
ax_b.set_title("Melanoma pathway perturbation")
label(ax_b, "b", x=-.22)
jak.to_csv(source / "Supplementary_Figure_4b_melanoma_pathway.tsv", sep="\t", index=False)

def genotype_points(variant, marker, tone, name):
    group = phenotype[phenotype.author_reported_deleterious_JAK1 == variant]
    ax_c.scatter(group.tumor_IHC_MHCII_pct, group.organoid_24h_IFNg_flow_MHCII_pct,
                 marker=marker, s=25, color=tone, edgecolor="black", linewidth=.4, label=name)


genotype_points(False, "o", COLORS["blood"], "Other (n = 12)")
genotype_points(True, "^", COLORS["tumor"], "Deleterious JAK1 (n = 3)")
ax_c.set(xlim=(-3, 99), ylim=(-4, 100), xticks=[0, 25, 50, 75],
         xlabel="Tumor MHC-II positive (%)", ylabel="Organoid MHC-II positive (%)")
ax_c.legend(loc="lower right", fontsize=6, borderaxespad=.55, handletextpad=.25)
ax_c.set_title("Colorectal organoids after IFN-γ")
label(ax_c, "c", x=-.22)
phenotype.to_csv(source / "Supplementary_Figure_4c_matched_MHCII.tsv", sep="\t", index=False)
save(fig, "Supplementary_Figure_4")
if "--proof" in sys.argv:
    fig.savefig(ROOT / "phase7" / "qa" / "Supplementary_Figure_4_proof.pdf")
