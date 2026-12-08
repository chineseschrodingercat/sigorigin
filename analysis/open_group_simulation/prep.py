import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from open_group import *
M, fx, des, con = load()
t=time.time(); f22, f11, ncommon = cibersort_fractions(M); print('fractions', time.time()-t, 'LM22 genes in mixture', ncommon)
f22.to_csv(OUT+'IM210_LM22_fractions_open.tsv', sep='\t'); f11.to_csv(OUT+'IM210_parent11_fractions_open.tsv', sep='\t')
print(f11.describe().T[['mean','50%','min','max']].round(3))
print('fit r median', f22.r.median(), 'nu counts', f22.nu.value_counts().to_dict())
# background universe
X = M.values
expressed = M.index[((X >= 1).mean(1) >= 0.2)]
pool = sorted(set(expressed) - set(P15) - set(P6))
rng = np.random.default_rng(SEED)
bg = sorted(rng.choice(pool, NBG, replace=False).tolist())
U = P15 + P6 + bg
assert all(g in M.index for g in P15 + P6)
pd.Series(U).to_csv(OUT+'open_group_gene_universe.txt', index=False, header=False)
print('universe', len(U), 'pool', len(pool))
