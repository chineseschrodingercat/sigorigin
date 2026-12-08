"""Shared typography, export, and geometry checks for the draft figures."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COLORS = {
    "neut": "#00837B", "neutrophil": "#00837B", "other": "#A6B1BD",
    "blood": "#007C76", "tumor": "#BD5940", "tissue": "#BD5940",
    "epithelial": "#BD5940", "epithelium": "#BD5940", "myeloid": "#426A96",
    "mono": "#426A96", "T": "#617A4C", "B": "#9876A2", "stromal": "#BE9254",
    "control": "#A6B1BD", "treatment": "#007C76", "accent": "#426A96",
    "gray": "#7D8790", "line": "#BAC2C8", "ink": "#000000", "light": "#E1E9E8",
}


def style():
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 7, "text.color": "black",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 1,
        "axes.labelsize": 8, "axes.labelweight": "bold", "axes.titlesize": 8,
        "axes.titleweight": "bold", "axes.titlepad": 5,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.minor.width": .5, "ytick.minor.width": .5,
        "xtick.major.pad": 3, "ytick.major.pad": 3, "xtick.top": False, "ytick.right": False,
        "axes.spines.top": True, "axes.spines.right": True,
        "legend.frameon": False, "legend.fontsize": 7, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white", "legend.labelcolor": "black",
    })


def label(ax, panel, x=-.16, y=1.04):
    artist = ax.text(x, y, panel, transform=ax.transAxes, fontweight="bold",
                     fontsize=10, ha="left", va="bottom", clip_on=False)
    artist.set_gid(f"panel-{panel}")
    return artist


def save(fig, stem):
    """Export the fixed layout and record print-boundary and axes geometry."""
    from matplotlib.text import Text
    import re
    for artist in fig.findobj(Text):
        old = artist.get_text()
        new = re.sub(r'(?<!Neut)IFN[- ]?15', 'NeutIFN-15', old).replace('NeutIFN15', 'NeutIFN-15')
        if old != new:
            artist.set_text(new)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.get_size_inches() * 25.4
    outside = []
    panels = []
    for ax in fig.axes:
        tight = ax.get_tightbbox(renderer)
        if tight is not None:
            box = tight.transformed(fig.dpi_scale_trans.inverted())
            if min(box.x0, box.y0, width / 25.4 - box.x1, height / 25.4 - box.y1) < -.01:
                outside.append(list(np.round(box.bounds, 3)))
        names = [text.get_gid() for text in ax.texts if (text.get_gid() or "").startswith("panel-")]
        panels.append({"panel_ids": names,
                       "bounds_mm": list(np.round(np.array(ax.get_position().bounds) * [width, height, width, height], 3))})
    metadata = {"final_size_mm": [round(width, 2), round(height, 2)], "outside_artwork": outside,
                "panels": panels}
    (HERE.parent / "qa" / f"{stem}_geometry.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    if outside:
        raise ValueError(f"{stem} has artwork outside the print canvas: {outside}")
    fig.savefig(HERE / f"{stem}.svg", dpi=600, metadata={"Date": None})
    fig.savefig(HERE / f"{stem}.png", dpi=600)
