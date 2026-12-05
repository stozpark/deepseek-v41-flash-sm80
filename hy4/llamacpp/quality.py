#!/usr/bin/env python3
"""Full-checkpoint teacher-forced logit gate using pinned llama-perplexity.

Baseline and candidate load identical GGUF. ubatch=1 intentionally exercises
decode kernels and crosses Top-K boundaries; use a real held-out corpus.
This does not claim a task-quality benchmark or bitwise model equivalence.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess

from bench import full_residency
from prepare import profile_groups

HERE=Path(__file__).resolve().parent
NUM=r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check_logits(path,ctx,chunks):
    with Path(path).open("rb") as f:
        header=f.read(20)
    if len(header)!=20 or header[:8]!=b"_logits_":
        raise RuntimeError("invalid baseline logits header")
    c,v,n=struct.unpack("<Iii",header[8:])
    if c!=ctx or n!=chunks or not 1000<=v<=1000000:
        raise RuntimeError(f"wrong context/vocab/chunks: {c},{v},{n}")
    nv=2*((v+1)//2)+4
    size=20+4*n*c+2*n*nv*(c-1-c//2)
    if Path(path).stat().st_size!=size:
        raise RuntimeError("incomplete or extra baseline logit data")
    return {"context":c,"vocab":v,"chunks":n,"scored_tokens":n*(c-1-c//2)}


def metric(log,pattern):
    hits=re.findall(pattern,log,re.M)
    if len(hits)!=1:
        raise RuntimeError("missing/ambiguous metric: "+pattern)
    x=float(hits[0])
    if not math.isfinite(x):
        raise RuntimeError("nonfinite quality metric")
    return x


def parse_quality(log):
    return {
        "mean_kld":metric(log,r"^\s*Mean\s+KLD:\s*("+NUM+r")"),
        "ln_ppl_ratio":metric(log,r"^\s*Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*("+NUM+r")"),
        "same_top_pct":metric(log,r"^\s*Same top p:\s*("+NUM+r")"),
    }


def accepted(m):
    # Conservative engineering gates, not measured universal tolerances.
    return (-0.001<=m["mean_kld"]<=0.01 and
            abs(m["ln_ppl_ratio"])<=0.01 and 98<=m["same_top_pct"]<=100)


def run_logged(cmd,log):
    print("HY4_QUALITY_RUN",Path(cmd[0]).parent.parent.name,log.name,flush=True)
    log.with_suffix(".cmd.json").write_text(json.dumps(cmd,indent=2))
    with log.open("w") as f:
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    text=log.read_text(errors="replace")
    full_residency(text)
    if re.search(r"\b(?:failed to (?:read|decode|open)|inconsistent vocabulary|error:)\b",text,re.I):
        raise RuntimeError("perplexity tool reported a failure")
    return text


def evaluate(model,corpus,work,out,baseline,candidate,split="layer",tensor_split="0",
             fa="on",cache_k="f16",cache_v="f16",long_context=8704):
    if long_context<8448:
        raise ValueError("long quality context must cross the 8192 direct-row threshold")
    profile_groups(baseline); profile_groups(candidate)
    out.mkdir(parents=True,exist_ok=False)
    input_meta={"model":str(model.resolve()),"corpus":str(corpus.resolve()),
                "corpus_sha256":digest(corpus),"candidate":candidate,
                "baseline":baseline}
    (out/"input.json").write_text(json.dumps(input_meta,indent=2))
    result={}
    for label,ctx,chunks in (("short",512,2),("long",long_context,1)):
        common=["-m",str(model.resolve()),"-f",str(corpus.resolve()),
                "-ngl","999","-ncmoe","0","--fit","off","-sm",split,
                "-ts",tensor_split,"-fa",fa,"-ctk",cache_k,"-ctv",cache_v,
                "-c",str(ctx),"-b","256","-ub","1","--chunks",str(chunks)]
        def binary(profile):
            b=work/f"build-{profile}"
            subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=b,check=True)
            return str((b/"bin/llama-perplexity").resolve())
        ref=out/(label+".logits")
        basebin=binary(baseline)
        log=run_logged([basebin,*common,"--save-all-logits",str(ref.resolve())],out/(label+"-base.log"))
        ppl=metric(log,r"Final estimate: PPL =\s*("+NUM+r")")
        if ppl<=0: raise RuntimeError("invalid baseline PPL")
        info=check_logits(ref,ctx,chunks)
        # Re-run the unchanged binary against its saved (compressed) logits.
        # A bad control invalidates the comparison; never relax limits.
        self_log=run_logged([basebin,*common,"--kl-divergence","--kl-divergence-base",str(ref.resolve())],
                            out/(label+"-control.log"))
        control=parse_quality(self_log)
        if not accepted(control):
            raise RuntimeError(f"baseline self-control failed: {control}")
        cand_log=run_logged([binary(candidate),*common,"--kl-divergence","--kl-divergence-base",str(ref.resolve())],
                            out/(label+"-candidate.log"))
        metrics=parse_quality(cand_log)
        result[label]={"reference":info,"baseline_ppl":ppl,"self_control":control,
                       "candidate":metrics,"pass":accepted(metrics),"logits_sha256":digest(ref)}
        (out/"quality.json").write_text(json.dumps(result,indent=2)+"\n")
        if not accepted(metrics):
            raise RuntimeError(f"quality rejected {candidate} at {label}: {metrics}")
    print("HY4_FULL_LOGIT_GATE=PASS",candidate,flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--work",type=Path,default=HERE/"work")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--baseline",default="baseline")
    p.add_argument("--candidate",required=True)
    p.add_argument("--long-context",type=int,default=8704)
    p.add_argument("--split",choices=["layer","row"],default="layer")
    p.add_argument("--tensor-split",default="0")
    p.add_argument("--fa",choices=["on","auto"],default="on")
    p.add_argument("--cache-k",default="f16")
    p.add_argument("--cache-v",default="f16")
    a=p.parse_args()
    if a.baseline==a.candidate or not a.model.is_file() or not a.corpus.is_file():
        raise ValueError("need local model, held-out corpus and distinct candidate")
    evaluate(a.model,a.corpus,a.work,a.out,a.baseline,a.candidate,a.split,
             a.tensor_split,a.fa,a.cache_k,a.cache_v,a.long_context)


if __name__=="__main__":
    main()
