"""Locations of inputs and outputs for the figure and document scripts.

Defaults follow the project layout (scripts two levels below the project root, inputs under data/,
figures under manuscript/figures/). Override with the environment variables NEUTIFN_ROOT,
NEUTIFN_DATA, NEUTIFN_FIGURES and NEUTIFN_MANUSCRIPT. data() accepts several candidate relative
paths, so that both the working layout (data/figure_source/...) and the layout obtained by
extracting Source data.zip under data/ are found."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
def _root():
    r = os.environ.get('NEUTIFN_ROOT')
    if r: return r
    d = HERE
    for _ in range(4):
        d = os.path.dirname(d)
        if os.path.isdir(os.path.join(d, 'data')): return d
    return os.path.dirname(os.path.dirname(HERE))
ROOT = _root()
DATA = os.environ.get('NEUTIFN_DATA', os.path.join(ROOT, 'data'))
FIGURES = os.environ.get('NEUTIFN_FIGURES', os.path.join(ROOT, 'manuscript', 'figures'))
MANUSCRIPT = os.environ.get('NEUTIFN_MANUSCRIPT', os.path.join(ROOT, 'manuscript'))
def data(*candidates):
    for c in candidates:
        p = os.path.join(DATA, *c.split('/'))
        if os.path.exists(p): return p
    raise FileNotFoundError('none of these inputs exists under %s: %s' % (DATA, ', '.join(candidates)))
def figure(stem):
    os.makedirs(FIGURES, exist_ok=True)
    return os.path.join(FIGURES, stem)
