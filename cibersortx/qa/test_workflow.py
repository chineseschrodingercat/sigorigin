"""Offline contract tests. Mock vendor and rank scorer produce no clinical results."""
from pathlib import Path
import sys,tempfile,json,hashlib
from unittest.mock import patch

import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cohort import load_cohort,read_lm,settings,write_mat,read_mat,P15,P6,HOME
from run import run_pipeline,cached
from science import simulate,patient_metrics,score_mat
from containers import Native

class Fixture:
    def __init__(self):
        self.calls={"fractions":0,"group":0,"hires":0,"score":0};self.interrupt=False

    def invoke(self,kind,inp,out,flags):
        opts=dict(zip(flags[::2],flags[1::2]));x=read_mat(inp/"mixture.tsv");classes=list(read_mat(inp/"signature.tsv"))
        self.calls[kind]+=1
        if kind=="fractions":
            f=pd.DataFrame(.1,index=x.columns,columns=classes);f["P-value"]=.01;f["Correlation"]=.7;f["RMSE"]=.2
            write_mat(f,out/"CIBERSORTx_Results.txt")
        elif kind=="group":
            f=read_mat(out/opts["--cibresults"]);assert f.index.equals(x.columns) and list(f.columns)==classes+["P-value","Correlation","RMSE"]
            if self.interrupt:self.interrupt=False;raise RuntimeError("fixture interruption")
            m=pd.DataFrame({k:x.mean(axis=1) for k in classes});v=m.copy();v.loc[:,:]=.45
            write_mat(m,out/"CIBERSORTxGEP_GEPs.txt");write_mat(v,out/"CIBERSORTxGEP_GEPs_CVs.txt")
        else:
            f=read_mat(inp/Path(opts["--cibresults"]).name);assert f.index.equals(x.columns) and list(f.columns)==classes
            assert len(x.columns)==298
            write_mat(x.iloc[:,::-1],out/"CIBERSORTxHiRes_NA_Neutrophils_Window37.txt")

    def score(self,job):
        self.calls["score"]+=1
        x=read_mat(job/"expression.tsv")
        sets=[l.split("\t") for l in (job/"sets.tsv").read_text().splitlines()]
        z=pd.DataFrame({line[0]:x.loc[line[1:]].mean(0) for line in sets})
        write_mat(z,job/"scores.tsv")
        (job/"scorer_session.txt").write_text("TEST DOUBLE - not GSVA")

def main():
    real,lab,cross=load_cohort();cfg=settings();cfg.update(simulated_NR=11,simulated_R=9)
    ids=real.columns;names=P15+P6+[f"BG{i}" for i in range(30)]
    rng=np.random.default_rng(398);x=pd.DataFrame(rng.poisson(22,(len(names),len(ids))),index=names,columns=ids)
    c=["Neutrophils"]+[f"T{i}" for i in range(9)]
    lm=pd.DataFrame(rng.uniform(1,10,(len(x),10)),index=x.index,columns=c)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);lmfile=root/"LM10.tsv";write_mat(lm,lmfile)
        _,cell,overlap=read_lm(lmfile,x,"auto");assert cell=="Neutrophils" and overlap==len(names)
        root=root/"run";root.mkdir();eng=Fixture()
        eng.interrupt=True
        try:run_pipeline(eng,x,lab,lm,cell,cfg,root,"observed")
        except RuntimeError as ex:assert "fixture interruption" in str(ex)
        else:raise AssertionError("interruption not detected")
        assert (root/"fractions/DONE.json").exists() and not (root/"group/observed/NR/DONE.json").exists()
        run_pipeline(eng,x,lab,lm,cell,cfg,root,"pilot");assert eng.calls["group"]==9 and eng.calls["hires"]==1
        assert json.loads((root/"summary.json").read_text())["upper_tail_empirical_p"] is None
        run_pipeline(eng,x,lab,lm,cell,cfg,root,"all")
        assert eng.calls["group"]==401 and eng.calls["fractions"]==1 and eng.calls["hires"]==1
        result=json.loads((root/"summary.json").read_text());assert result["completed_group_comparisons"]==200 and result["group_status"]=="complete" and result["estimable_permutations"]==199
        tbl=pd.read_csv(root/"group_curve.tsv",sep="\t");q=(1+(tbl.group_simulated_auc[1:]>=tbl.group_simulated_auc[0]).sum())/200
        assert result["upper_tail_empirical_p"]==q and result["patient_level_HiRes"]["n"]==298
        calls=eng.calls.copy();run_pipeline(eng,x,lab,lm,cell,cfg,root,"all");assert calls==eng.calls
        f=root/"fractions/relative.tsv";f.write_text("damaged")
        try:cached(root,"fractions",lambda p:None)
        except RuntimeError as ex:assert "Changed" in str(ex)
        else:raise AssertionError("damaged checkpoint accepted")
        qdir=root/"missing";qdir.mkdir()
        z,inf=score_mat(eng,x.drop(index=P15[0]),{"NeutIFN15":P15},cfg,qdir)
        assert not len(z.columns) and inf["missing_or_invariant"]["NeutIFN15"]==[P15[0]]
        stub=Native("dry@example.edu","EXAMPLE-NOT-A-TOKEN")
        class Reply:
            returncode=0
            stdout=b"EXAMPLE-NOT-A-TOKEN dry@example.edu http://cibersortx.stanford.edu/inc/ajax.validate.php?token=EXAMPLE-NOT-A-TOKEN"
        with patch("containers.subprocess.run",return_value=Reply()) as call:
            stub.invoke("group",qdir,qdir,["--mixture","mixture.tsv"])
            assert stub.token not in str(call.call_args.args) and stub.user not in str(call.call_args.args)
            assert stub.token not in (qdir/"vendor.log").read_text() and stub.user not in (qdir/"vendor.log").read_text()
        testroot=root/"subgroup-refits";testroot.mkdir()
        other=Fixture();run_pipeline(other,x,lab,lm,cell,{**cfg,"fraction_scope":"per_group"},testroot,"pilot")
        assert other.calls["fractions"]==9
        result={"status":"PASS","inputs":{"genes":len(real),"patients":len(lab),"responders":68,"permutations":199},
          "fixture_full_group_jobs":400,"fixture_covered_assignments":200,"hires_all_patient_ids":298,
          "retry_resume_integrity_checks":True,"subgroup_refit_option":True,"incomplete_panel_handling":True,
          "credential_command_and_log_redaction":True,"vendor_and_exact_GSVA_executed":False}
        print(json.dumps(result,indent=2));(HOME/"qa/offline_validation.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
