"""File locations for the open response-group simulation.

Set NEUTIFN15_ROOT to the project root if this directory is not analysis/open_group_simulation
inside it. Inputs are distributed in "CIBERSORTx inputs.zip" (folder open_group_designs/).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get('NEUTIFN15_ROOT', Path(__file__).resolve().parents[2]))
INPUTS = ROOT / 'data' / 'open_group_simulation' / 'inputs'
OUT = ROOT / 'data' / 'open_group_simulation'
FIG_SOURCE = ROOT / 'data' / 'figure_source'
FIGURES = ROOT / 'manuscript' / 'figures'
LM22_FILE = INPUTS / 'LM22.RData'
# LM22 (Newman et al., Nat Methods 2015) as packaged with the MIXTURE R package
LM22_URL = 'https://raw.githubusercontent.com/elmerfer/MIXTURE/master/data/LM22.RData'
