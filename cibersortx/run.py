"""IMvigor210 CIBERSORTx workflow. Use Run.ps1 on Windows."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from cohort import HOME,P15,SETS,FILES,digest,save_json,read_mat,write_mat,load_cohort,read_lm,settings
from containers import Native,IMAGES,SCORER,docker,setup
from science import get_fractions,get_profile,get_hires,simulate,score_mat,auc,patient_metrics

def state_file(d):return d/"DONE.json"

def cached(root,stage,produce):
    dest=root/stage
    if state_file(dest).exists():
        ref=json.loads(state_file(dest).read_text())
        if all((dest/k).is_file() and digest(dest/k)==v for k,v in ref.items()):
            return dest
        raise RuntimeError(f"Changed completed files in {dest}. Preserve or move that step directory before retrying.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=dest.name+".running-",dir=dest.parent))
    try:
        produce(tmp)
        hashes={p.relative_to(tmp).as_posix():digest(p) for p in tmp.rglob("*") if p.is_file()}
        if not hashes:raise RuntimeError("Step produced no files")
        save_json(state_file(tmp),hashes)
        tmp.rename(dest)
    except BaseException:
        print("Unfinished step retained:",tmp,flush=True)
        raise
    print("Completed",stage,flush=True)
    return dest

def run_pipeline(engine,expr,labs,lm,cell,cfg,root,upto):
    classes=list(lm.columns)
    def estimate_fractions(ids,stage):
        def produce(out):
            with tempfile.TemporaryDirectory(dir=root) as td:
                job=Path(td);write_mat(expr.loc[:,ids],job/"mixture.tsv");write_mat(lm,job/"signature.tsv")
                engine.invoke("fractions",job,out,["--mixture","/src/data/mixture.tsv","--sigmatrix","/src/data/signature.tsv",
                    "--QN",str(cfg["quantile_normalization"]).upper()])
            f=get_fractions(out,ids,classes);write_mat(f,out/"relative.tsv")
        return read_mat(cached(root,stage,produce)/"relative.tsv")
    common=estimate_fractions(expr.columns,"fractions")
    def score_bulk(out):
        with tempfile.TemporaryDirectory(dir=root) as td:
            job=Path(td);z,info=score_mat(engine,expr,SETS,cfg,job)
            if len(z.columns)!=2:raise ValueError("Measured bulk missing comparator genes")
            write_mat(z,out/"patient_scores.tsv");save_json(out/"qc.json",info)
            shutil.copy2(job/"scorer_session.txt",out/"scorer_session.txt")
    bulk=read_mat(cached(root,"bulk",score_bulk)/"patient_scores.tsv")

    def run_group(name,group):
        y=labs[name];ids=y.index[y.eq(int(group=="R"))]
        fractions=(common.loc[ids] if cfg["fraction_scope"]=="cohort" else estimate_fractions(ids,f"refitted_fractions/{name}/{group}"))
        def produce(out):
            with tempfile.TemporaryDirectory(dir=root) as td:
                job=Path(td);write_mat(expr.loc[:,ids],job/"mixture.tsv");write_mat(lm,job/"signature.tsv")
                (job/"classes.tsv").write_text("\t".join(classes)+"\n",encoding="utf8")
                write_mat(fractions,out/"fractions.tsv")
                engine.invoke("group",job,out,["--mixture","mixture.tsv","--sigmatrix","signature.tsv","--classes","classes.tsv",
                    "--cibresults","fractions.tsv","--threads",str(cfg["threads"]),"--nsampling",str(cfg["group_subsamples"]),
                    "--QN",str(cfg["quantile_normalization"]).upper()])
            p=get_profile(out,cell,cfg["group_mean_file"])
            write_mat(p,out/"neutrophil_profile.tsv")
            (out/"group_sample_ids.txt").write_text("\n".join(ids)+"\n",encoding="utf8")
        return read_mat(cached(root,f"group/{name}/{group}",produce)/"neutrophil_profile.tsv")

    def evaluate_group(name):
        nr=run_group(name,"NR");r=run_group(name,"R")
        def produce(out):
            mat,simqc=simulate(nr,r,cfg)
            with tempfile.TemporaryDirectory(dir=root) as td:
                z,scoreqc=score_mat(engine,mat,{"NeutIFN15":P15},cfg,Path(td))
            info={"assignment":name,"estimand":"simulated_group_profile_AUC","simulation":simqc,"scoring":scoreqc,
                  "auc":None,"R":int(labs[name].sum()),"NR":int((labs[name]==0).sum())}
            if "NeutIFN15" in z:
                z["simulated_response"]=[int(k.startswith("R_")) for k in z.index]
                info["auc"]=auc(z.simulated_response,z.NeutIFN15)
                write_mat(z,out/"simulated_scores.tsv")
            save_json(out/"result.json",info)
        return cached(root,f"group/{name}/comparison",produce)

    def hires(out):
        with tempfile.TemporaryDirectory(dir=root) as td:
            job=Path(td);write_mat(expr,job/"mixture.tsv");write_mat(lm,job/"signature.tsv")
            (job/"classes.tsv").write_text("\t".join(classes)+"\n",encoding="utf8")
            write_mat(common[classes],job/"proportions.tsv")
            shutil.copy2(job/"proportions.tsv",out/"proportions.tsv")
            engine.invoke("hires",job,out,["--mixture","/src/data/mixture.tsv","--sigmatrix","/src/data/signature.tsv",
                "--classes","/src/data/classes.tsv","--cibresults","/src/data/proportions.tsv","--heatmap","FALSE","--threads",str(cfg["threads"])])
            d=get_hires(out,cell,expr.columns)
            (out/"hires_missing_per_gene.tsv").write_text(d.isna().sum(axis=1).rename("n_missing").to_csv(sep="\t"),encoding="utf8")
            z,info=score_mat(engine,d,{"NeutIFN15":P15},cfg,job)
            if len(z.columns):write_mat(z,out/"patient_scores.tsv")
            save_json(out/"coverage.json",info);save_json(out/"result.json",patient_metrics(z,labs,bulk))
    # A failed HiRes fit must not discard viable Group comparisons, or vice versa.
    errors=[]
    observed_ok=False
    try:
        if upto in ("observed","pilot","all"):
            try:
                result=evaluate_group("observed")
                observed_ok=json.loads((result/"result.json").read_text())["auc"] is not None
                if not observed_ok:
                    print("Observed full-panel AUC unavailable; inspect Group coverage. Permutations paused.",flush=True)
            except (ValueError,RuntimeError) as ex:
                errors.append(f"Group: {ex}")
        if upto in ("hires","pilot","all"):
            try:
                cached(root,"hires",hires)
            except (ValueError,RuntimeError) as ex:
                errors.append(f"HiRes: {ex}")
        n={"all":199,"pilot":3}.get(upto,0)
        if observed_ok:
            for i in range(1,n+1):
                evaluate_group(f"permutation_{i:03}")
                if i%10==0:summarize(root,labs,bulk)
    finally:
        summarize(root,labs,bulk)
    if errors:raise RuntimeError(" / ".join(errors))

def summarize(root,labs,bulk):
    rows=[]
    for k in labs:
        d=root/"group"/k/"comparison"
        if not state_file(d).is_file():continue
        o=json.loads((d/"result.json").read_text())
        rows.append(dict(assignment=k,group_simulated_auc=o["auc"],measured_mixed_IFNg6_auc=auc(labs[k],bulk.loc[labs.index,"IFNg6"]),
                         usable_background=o["scoring"]["genes_used"],missing_panel=",".join(o["scoring"]["missing_or_invariant"]["NeutIFN15"])))
    r=pd.DataFrame(rows);info={"completed_group_comparisons":len(rows),"expected_permutations":199,
                              "group_status":"pending","estimable_permutations":0,
                              "upper_tail_empirical_p":None,"published_group_AUC":0.9681,"published_mixed_IFNg6_AUC":0.5011}
    if rows:
        temp=root/"group_curve.tmp";r.to_csv(temp,sep="\t",index=False);temp.replace(root/"group_curve.tsv")
        obs=r.loc[r.assignment=="observed","group_simulated_auc"]
        info["estimable_permutations"]=int(r.loc[r.assignment!="observed","group_simulated_auc"].notna().sum())
        info["group_status"]=("observed_not_estimable" if len(obs) and obs.isna().all() else
                              "permutations_incomplete" if len(r)<200 else
                              "one_or_more_permutations_not_estimable")
        if len(r)==200 and r.group_simulated_auc.notna().all():
            info["group_status"]="complete"
            orig=r.loc[r.assignment=="observed","group_simulated_auc"].item();null=r.loc[r.assignment!="observed","group_simulated_auc"]
            info.update(observed=orig,null_quantiles=np.quantile(null,[.025,.5,.975]).tolist(),
                        upper_tail_empirical_p=(1+int((null>=orig).sum()))/200)
    hp=root/"hires/result.json"
    if hp.is_file():info["patient_level_HiRes"]=json.loads(hp.read_text())
    tmp=root/"summary.tmp";save_json(tmp,info);tmp.replace(root/"summary.json")

def identity(lm_path,cfg,cell,overlap,scorer_id):
    return {"lm10_sha256":digest(lm_path),"study_inputs":FILES,"cell":cell,"signature_overlap":overlap,
            "settings":cfg,"vendor_images":IMAGES,"scorer_image_id":scorer_id,
            "code":{p:digest(HOME/p) for p in ["run.py","cohort.py","containers.py","science.py","relay.py","scorer/Dockerfile","scorer/score.R"]}}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["check","setup","observed","hires","pilot","all"])
    parser.add_argument("--lm10",type=Path,default=HOME/"incoming/LM10.tsv");parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    if args.stage=="setup":setup();return
    cfg=settings();expr,labs,cross=load_cohort()
    print(f"Verified {len(expr):,} genes, {len(cross)} original specimens, {len(labs)} evaluable patients, 68 R / 230 NR and 199 fixed permutations.",flush=True)
    if args.stage=="check":
        print("Docker CLI:",shutil.which("docker") or "not installed")
    if args.stage=="check" and not args.lm10.exists():
        print("LM10 pending:",args.lm10);return
    if args.wait and not args.lm10.is_file():
        print("Waiting for completed LM10 file (copy under a temporary name first, then rename). Ctrl+C cancels.",flush=True)
        while not args.lm10.is_file():time.sleep(10)
    lm,cell,overlap=read_lm(args.lm10,expr,cfg["neutrophil_column"])
    print(f"LM10: {len(lm)} genes; {overlap} shared; neutrophil column: {cell}",flush=True)
    if args.stage=="check":return
    engine=Native(os.environ.pop("CSX_ACCOUNT",""),os.environ.pop("CSX_TOKEN",""))
    image_id=docker("image","inspect","--format","{{.Id}}",SCORER,quiet=True)
    ident=identity(args.lm10,cfg,cell,overlap,image_id)
    run_id=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:20]
    root=HOME/"runs"/run_id;root.mkdir(parents=True,exist_ok=True)
    print("Output:",root,flush=True)
    try:
        with FileLock(str(root/"run.lock"),timeout=0):
            save_json(root/"protocol.json",ident)
            with engine.connected():run_pipeline(engine,expr,labs,lm,cell,cfg,root,args.stage)
    except Timeout:raise SystemExit("This configuration already has an active run.")
if __name__=="__main__":
    try:main()
    except (FileNotFoundError,ValueError,RuntimeError) as e:sys.exit(str(e))
