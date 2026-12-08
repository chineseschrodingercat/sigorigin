"""Run unmodified, digest-pinned Linux containers, with an isolated licence path."""
import json
import os
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote
from cohort import HOME, digest

IMAGES={
 "fractions":"cibersortx/fractions@sha256:9dc06b0a3f58d12a81cc962c9d2147b2b5edb6743f44dc2ac6d3f59fe7418edc",
 "group":"cibersortx/gep@sha256:bfd824a6be2604aeb89fe2ef1f38cedf00abcd550789944f493bbb918a86b6d8",
 "hires":"cibersortx/hires@sha256:e8da6850311d163e33a343d29a0d2ffc8b18c1ec4604995b8285c7bc2017c83e",
 "relay":"python@sha256:d76f585fb0d5107dd47143da5e61554fd9cae656a30f3470f815cb8475769b6a"}
ENTRY={"fractions":"./CIBERSORTxFractions","group":"Rscript R_modules/CIBERSORTxGEP.R","hires":"./CIBERSORTxHiRes"}
SCORER="imvigor-gsva:1.47.3-"+digest(HOME/"scorer/Dockerfile")[:8]+digest(HOME/"scorer/score.R")[:8]

def docker(*args, quiet=False):
    p=subprocess.run(["docker",*args],capture_output=quiet,text=True,encoding="utf8",errors="replace")
    if p.returncode:raise RuntimeError("Docker "+args[0]+" failed. "+((p.stderr or "")[-800:] if quiet else "See output above."))
    return (p.stdout or "").strip()

def setup():
    if not shutil.which("docker"):raise RuntimeError("Docker Desktop with Linux containers is required. See README.md.")
    if docker("info","--format","{{.OSType}}",quiet=True)!="linux":raise RuntimeError("Select the Linux container engine")
    for img in IMAGES.values():
        docker("pull","--platform","linux/amd64",img)
    docker("build","--platform","linux/amd64","-t",SCORER,str(HOME/"scorer"))
    docker("run","--rm","--network","none",SCORER,"--smoke")

def volume(src,dst,ro=True):
    if "," in str(src):raise ValueError("Choose a path without commas for Docker bind mounts")
    return ["--mount",f"type=bind,source={Path(src).resolve()},target={dst}"+(",readonly" if ro else "")]

class Native:
    def __init__(self,username,token):
        if not username or not token or any(ch in username+token for ch in "\r\n\x00"):
            raise ValueError("Missing or invalid local credentials")
        self.user=username; self.token=token
        uid=uuid.uuid4().hex[:12]
        self.network="imvigor-private-"+uid;self.relay="imvigor-license-"+uid

    @contextmanager
    def connected(self):
        docker("network","create","--internal",self.network,quiet=True)
        try:
            docker("run","-d","--rm","--network","bridge","--name",self.relay,
                   *volume(HOME/"relay.py","/opt/relay.py"), IMAGES["relay"],"python","/opt/relay.py",quiet=True)
            try:
                docker("network","connect","--alias","license-relay",self.network,self.relay,quiet=True)
                for i in range(12):
                    try:
                        docker("exec",self.relay,"python","-c","import socket;socket.create_connection(('127.0.0.1',8787),2).close()",quiet=True)
                        break
                    except RuntimeError:
                        if i==11:raise
                        time.sleep(.25)
                yield self
            finally:
                docker("stop",self.relay,quiet=True)
        finally:
            docker("network","rm",self.network,quiet=True)

    def invoke(self,kind,inp,out,flags):
        # Credentials are passed over stdin. Docker metadata contains only this static wrapper.
        shell=('IFS= read -r userid && IFS= read -r cred && exec '+ENTRY[kind]+
               ' --username "$userid" --token "$cred" "$@"')
        opts=[]
        for name in ["http_proxy","https_proxy","HTTP_PROXY","HTTPS_PROXY"]:
            opts+=["-e",name+"=http://license-relay:8787"]
        args=["docker","run","--rm","--log-driver","none","-i","--platform","linux/amd64","--network",self.network,
              *opts,*volume(inp,"/src/data",False),*volume(out,"/src/outdir",False),
              "--entrypoint","/bin/sh",IMAGES[kind],"-c",shell,"csx",*flags]
        p=subprocess.run(args,input=(self.user+"\n"+self.token+"\n").encode(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        msg=p.stdout.decode("utf8","replace")
        # Remove credentials (including URL-encoded and whole auth URLs) before writing diagnosis.
        import re
        msg=re.sub(r'(?i)https?://[^\s]*ajax\.validate[^\s]*','[licence endpoint]',msg)
        for value in [self.token,quote(self.token,safe=""),self.user,quote(self.user,safe="")]:
            msg=msg.replace(value,"[redacted]")
        (out/"vendor.log").write_text(msg,encoding="utf8")
        if p.returncode:raise RuntimeError(f"Vendor {kind} failed ({p.returncode}); see redacted vendor.log.")

    def score(self,folder):
        docker("run","--rm","--platform","linux/amd64","--network","none",*volume(folder,"/job",False),SCORER)
