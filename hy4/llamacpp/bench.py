#!/usr/bin/env python3
"""Matched ABBA llama-bench with actual cached context depth.

No speed claim without complete GPU residency and matched settings.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

HERE=Path(__file__).resolve().parent


def full_residency(log):
    rows=re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU",log)
    if not rows or any(int(a)!=int(b) or int(b)!=79 for a,b in rows):
        raise RuntimeError("Hy4 78 layers + output were not verified GPU-resident")


def rows_by_depth(data,depths):
    rows={}
    for row in data:
        if int(row["n_prompt"])!=0 or int(row["n_gen"])<=0:
            raise RuntimeError("unexpected prefill/mixed measurement")
        d=int(row["n_depth"]); t=float(row["avg_ts"])
        if d in rows or not math.isfinite(t) or t<=0:
            raise RuntimeError("invalid duplicate or nonfinite result")
        rows[d]=row
    if set(rows)!=set(depths):
        raise RuntimeError("missing matched decode depths")
    return rows


def summarize(records,depths,base,cand):
    out={}
    for d in depths:
        group={p:[float(r["rows"][d]["avg_ts"]) for r in records if r["profile"]==p]
               for p in (base,cand)}
        if any(len(v)!=2 for v in group.values()):
            raise RuntimeError("ABBA needs two runs per arm")
        a,b=[statistics.median(group[p]) for p in (base,cand)]
        out[str(d)]={"baseline_tps":a,"candidate_tps":b,"speedup":b/a,
                     "baseline_runs":group[base],"candidate_runs":group[cand]}
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--baseline",default="baseline")
    p.add_argument("--candidate",required=True)
    p.add_argument("--work",type=Path,default=HERE/"work")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--depths",default="0,4096,32768")
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--reps",type=int,default=3)
    p.add_argument("--ubatch",type=int,default=512)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--split",choices=["layer","row"],default="layer")
    p.add_argument("--tensor-split",default="0")
    p.add_argument("--fa",choices=["on","auto"],default="on")
    p.add_argument("--cache-k",default="f16")
    p.add_argument("--cache-v",default="f16")
    p.add_argument("--profile-only",action="store_true",
                   help="diagnose scheduler assignment, do not report speed")
    p.add_argument("--audit-profile",choices=["baseline","candidate"],default="baseline")
    a=p.parse_args()
    if a.baseline==a.candidate or not a.model.is_file():
        raise RuntimeError("need distinct profiles and existing model")
    if a.ubatch>a.batch or not 0<a.ubatch<=8192:
        raise RuntimeError("invalid ubatch")
    depths=[int(x) for x in a.depths.split(",")]
    if len(set(depths))!=len(depths) or min(depths)<0 or a.tokens<1 or a.reps<1:
        raise RuntimeError("invalid measurements")
    a.out.mkdir(parents=True,exist_ok=False)
    # All eight physical GPU IDs must be visible to the process. CUDA_VISIBLE_DEVICES
    # can explicitly choose eight; use the same visibility and placement in every arm.
    topo=subprocess.check_output(["nvidia-smi","topo","-m"],text=True)
    (a.out/"topology.txt").write_text(topo)
    info=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,compute_cap,memory.total,driver_version",
                                  "--format=csv,noheader"],text=True)
    (a.out/"gpus.txt").write_text(info)
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    indices=[x.strip() for x in visible.split(",")] if visible is not None else [l.split(",")[0].strip() for l in info.splitlines()]
    if len(indices)!=8 or len(set(indices))!=8:
        raise RuntimeError("requires exactly eight visible GPUs")
    gpu_lines={l.split(",")[0].strip():l for l in info.splitlines()}
    if any(i not in gpu_lines or not re.search(r"A100.*8\.0",gpu_lines[i]) for i in indices):
        raise RuntimeError("requires eight physical A100 GPUs; use numeric CUDA_VISIBLE_DEVICES")
    records=[]
    order=[a.baseline if a.audit_profile=="baseline" else a.candidate] if a.profile_only else [a.baseline,a.candidate,a.candidate,a.baseline]
    for i,profile in enumerate(order):
        build=a.work/f"build-{profile}"
        subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=build,check=True)
        cmd=[str((build/"bin/llama-bench").resolve()),"-m",str(a.model.resolve()),
             "-ngl","999","-ncmoe","0","-sm",a.split,"-ts",a.tensor_split,
             "-fa",a.fa,"-ctk",a.cache_k,"-ctv",a.cache_v,
             "-lm","none","-b",str(a.batch),"-ub",str(a.ubatch),"-v","-o","json",
             "-p","0","-n",str(1 if a.profile_only else a.tokens),
             "-d",a.depths,"-r",str(1 if a.profile_only else a.reps)]
        env=dict(os.environ)
        if a.profile_only:
            env["GGML_SCHED_DEBUG"]="2"
            env["GGML_CUDA_GRAPH_DEBUG"]="1"
        else:
            env.pop("GGML_SCHED_DEBUG",None)
            env.pop("GGML_CUDA_GRAPH_DEBUG",None)
        path=a.out/f"{i}-{profile}"
        path.with_suffix(".cmd.json").write_text(json.dumps(cmd,indent=2))
        with path.with_suffix(".json").open("w") as stdout,path.with_suffix(".log").open("w") as stderr:
            subprocess.run(cmd,stdout=stdout,stderr=stderr,env=env,check=True)
        log=path.with_suffix(".log").read_text(errors="replace")
        full_residency(log)
        rows=rows_by_depth(json.loads(path.with_suffix(".json").read_text()),depths)
        expected_tokens=1 if a.profile_only else a.tokens
        if any(int(row["n_gen"])!=expected_tokens for row in rows.values()):
            raise RuntimeError("unexpected generated token count")
        if not a.profile_only:
            records.append({"profile":profile,"rows":rows})
        print("HY4_BENCH_ARM=PASS",profile,i,flush=True)
        time.sleep(2)
    if not a.profile_only:
        # Check recorded parameters from actual benchmark output across every arm.
        # Do not compare different model, cache, batch or GPU placement settings.
        keys=("model_filename","model_size","model_n_params","n_batch","n_ubatch",
              "n_threads","type_k","type_v","n_gpu_layers","n_cpu_moe","split_mode",
              "main_gpu","no_kv_offload","flash_attn","tensor_split","devices",
              "n_prompt","n_gen","n_depth","fit_target","fit_min_ctx")
        for d in depths:
            ref=records[0]["rows"][d]
            for run in records[1:]:
                row=run["rows"][d]
                if any(ref.get(k)!=row.get(k) for k in keys):
                    raise RuntimeError("mismatched benchmark settings")
        result=summarize(records,depths,a.baseline,a.candidate)
        (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
