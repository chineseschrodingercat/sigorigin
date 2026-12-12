"""Reconstruct the supplied 141-list library and audit symbol-level provenance without changing frozen data."""
from programs import *
import hashlib,re,io,contextlib
from collections import defaultdict
hg=ROOT/'data/original_inputs/phase4/clinical/sources/HGNC_complete.tsv'
eco=ROOT/'data/original_inputs/phase7/inputs'
pilot=SOURCE/'clinical_pancohort_benchmark/source_fidelity_28sigs_membership.tsv'
neu=ROOT/'data/original_inputs/phase4/orthogonal/sources/NeuMap_human_Table4.xlsx'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def replay():
    out=Q/'replay_catalog';out.mkdir(exist_ok=True)
    script=ast.parse((CODE/file).read_text(encoding='utf8'))
    src=ast.Module(body=[i for i in script.body if isinstance(i,ast.FunctionDef) and i.name in ['clean_genes','build_oa_signature_compendium']],type_ignores=[])
    ctx={'ROOT':ROOT,'DATA':D/'src','OUT':out,'OA':OA,'SUPP':OA/'suppl_tables','pd':pd,'np':np,'re':re,'json':json,'ALIAS_MAP':aliases}
    exec(compile(src,'<paper library builder>','exec'),ctx)
    raw=[]
    def watcher(l):
        gl=list(l);raw.append(list(dict.fromkeys([str(i).strip() for i in gl if pd.notna(i) and str(i).strip() and str(i).strip().lower()!='nan'])))
        return clean0(gl)
    clean0=ctx['clean_genes'];ctx['clean_genes']=watcher
    with contextlib.redirect_stdout(io.StringIO()):
        rows=ctx['build_oa_signature_compendium']()
    assert len(rows)==len(raw)==141
    assert set(r['signature'] for r in rows)==set(catalog.index)
    for r in rows:
        assert r['genes']==members[r['signature']],r['signature']
        assert r['design_type']==catalog.loc[r['signature'],'design_type']
        assert r['named_parent']==catalog.loc[r['signature'],'named_parent']
    return {r['signature']:gl for r,gl in zip(rows,raw)}
def files():
    by_name={p.name:p for p in OA.rglob('*') if p.is_file()}
    by_name[pilot.name]=pilot;by_name[neu.name]=neu
    sh=tab('oa_sources_sha256')
    rr=[]
    for r in sh.itertuples():
        f=OA.parent/r.file
        rr.append(dict(file=r.file,exists=f.exists(),declared=r.sha256,recalculated=sha(f) if f.exists() else 'missing',matched=f.exists() and sha(f).lower()==r.sha256.lower()))
    verify=pd.DataFrame(rr);save(verify,'provenance_37_existing')
    print('Original manifest validation',len(verify),verify.matched.sum())
    rec=[]
    for name in sorted(set(catalog.primary_file)|{'Gavish_2023_3CA_MP_list.json','IOBR_signature_collection.json'}):
        f=by_name[name]
        rec.append(dict(filename=f.name,location=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha256=sha(f),listed_in_37=f.name in {Path(r.file).name for r in sh.itertuples()},n_lists=(catalog.primary_file==name).sum()))
    for f in [eco/'ecotyper_Fibroblasts.tsv',eco/'ecotyper_Monocytes.and.Macrophages.tsv',hg,CODE/file]:
        rec.append(dict(filename=f.name,location=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha256=sha(f),listed_in_37=False,n_lists=0))
    tabout=pd.DataFrame(rec)
    save(tabout,'provenance_inputs')
    print('source files not represented',tabout[(tabout.n_lists>0)&~tabout.listed_in_37][['filename','n_lists']].to_string(index=False))
    return tabout
class Normalize:
    def __init__(self):
        h=pd.read_table(hg,dtype=str,keep_default_na=False,low_memory=False)
        h=h[h.status=='Approved']
        self.official=set(h.symbol)
        rev=defaultdict(set);alts=defaultdict(set)
        for z in h.itertuples():
            for a in z.prev_symbol.split('|'):
                if a:rev[a].add(z.symbol)
            for a in z.alias_symbol.split('|'):
                if a:alts[a].add(z.symbol)
        self.rev={k:next(iter(v)) for k,v in rev.items() if len(v)==1}
        self.alt={k:next(iter(v)) for k,v in alts.items() if len(v)==1}
    def resolve(self,g,broad=False):
        if g in self.official:return g,'HGNC current'
        if g in self.rev:return self.rev[g],'unique previous'
        if g in aliases and aliases[g] in self.official:return aliases[g],'paper crosswalk'
        if g.replace('.','-') in self.official:return g.replace('.','-'),'dot to approved hyphen'
        if broad and g in self.alt:return self.alt[g],'single alias, exploratory'
        return g,'unresolved kept literally'
    def mapgenes(self,gi,broad=False):
        by=defaultdict(list)
        for g in gi:
            h,mode=self.resolve(g,broad);by[h].append(g)
        # prefer approved if an assay contains both approved and a previous name
        return {h:h if h in v else v[0] for h,v in by.items() if h in v or len(v)==1}
def inspect():
    raw=replay();tabh=files()
    mapper=Normalize()
    rr=[];nn=[]
    for s,r in catalog.iterrows():
        cov=raw[s]
        source='publication supplementary or repository' if r.retrieval_channel.startswith('Primary_') else r.retrieval_channel
        for g in members[s]:
            h,mode=mapper.resolve(g)
            rr.append(dict(signature=s,gene=g,in_source_input=g in cov,canonical=h,mode=mode))
        nn.append(dict(signature=s,declared_symbols=len(members[s]),unique_source_symbols=len(cov),canonical_keys=len({mapper.resolve(g)[0] for g in members[s]}),added=';'.join(sorted(set(members[s])-set(cov))),retrieval=source))
    df=pd.DataFrame(rr);dn=pd.DataFrame(nn)
    save(df,'symbol_key_audit');save(dn,'source_membership_counts')
    print('SOURCE',len(df),dn.unique_source_symbols.sum(),dn.canonical_keys.sum(),len(set(df.gene)),len(set(df.canonical)))
    print(df.groupby('mode').size());print(dn.loc[dn.declared_symbols!=dn.canonical_keys,['signature','declared_symbols','unique_source_symbols','canonical_keys','added']].to_string(index=False)[:1300])
    rec=[]
    for name,pre in [('Fibroblasts','Fibroblast '),('Monocytes.and.Macrophages','Monocyte/macrophage ')]:
        t=pd.read_table(eco/('ecotyper_'+name+'.tsv'),index_col=0)
        for k,q in t.groupby('State'):
            sig=pre+str(k)
            if sig not in raw:continue
            gl=q.Gene.astype(str).tolist()
            rec.append(dict(signature=sig,original_rows=len(q),original_unique=len(set(gl)),frozen_raw=len(raw[sig]),only_input=';'.join(sorted(set(raw[sig])-set(gl))),only_original=';'.join(sorted(set(gl)-set(raw[sig])))))
    save(pd.DataFrame(rec),'ecotyper_original_check');print('EcoTyper',len(rec),sum(not (v['only_input']+v['only_original']) for v in rec))
    print('nonconfirmed',[(v['signature'],v['only_input'][:70],v['only_original'][:70]) for v in rec if v['only_input']+v['only_original']][:3])
if __name__=='__main__':inspect()
