#!/usr/bin/env python3
"""Select real measured SM80 candidates, not estimated speedups.

1. Native build + mandatory GPU correctness per candidate.
2. Screen decode-shape microbenchmarks; retain faster isolated candidates.
3. Rebuild/test combinations, run matched full-model ABBA.
4. Only label a winner accepted after teacher-forced short/long logit gate.
All failures/results are recorded. Does not start/modify a serving process.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
from check_tests import clean,check_coverage,expected_cases
from prepare import profile_groups
from quality import evaluate

HERE=Path(__file__).resolve().parent


def perf_rows(text,group):
    check_coverage(text,group,True)
    rows={}
    for line in clean(text).splitlines():
        m=re.search(r"\b([A-Z0-9_]+)\((.*)\):\s*[1-9]\d* runs\s*-\s*(\d+(?:\.\d+)?) us/run",line)
        if not m: continue
        params=dict(re.findall(r"(?:^|,)([A-Za-z0-9_]+)=(\[[^\]]*\]|[^,]+)",m[2]))
        us=float(m[3])
        if not math.isfinite(us) or us<=0: continue
        for op,expected in expected_cases()[group]:
            if m[1]==op and all(params.get(k)==str(v) for k,v in expected.items()):
                key=json.dumps([op,expected],sort_keys=True)
                rows.setdefault(key,[]).append(us)
    return {k:statistics.median(v) for k,v in rows.items()}


def target_case(key,group):
    op,p=json.loads(key)
    if group=="quant":
        return p.get("n")==1 and p.get("m")!=2049
    if group=="indexer":
        return p["type_K"] in ("f16","q8_0") and p["nb"]==1
    if group=="topk":
        return p["ne"].split(",")[1]=="1"
    return True


def score(base,cand,group):
    keys=[k for k in base if target_case(k,group)]
    if not keys or any(k not in cand for k in keys):
        raise RuntimeError("incomplete decode-shape timing")
    ratios=[base[k]/cand[k] for k in keys]
    return {"geomean_speedup":statistics.geometric_mean(ratios),
            "worst_case":min(ratios),"cases":len(keys)}


def eligible(metric,minimum=1.02):
    return metric["geomean_speedup"]>=minimum and metric["worst_case"]>=0.90


def full_score(comparison):
    ratios=[float(r["speedup"]) for r in comparison.values()]
    if not ratios or any(not math.isfinite(x) or x<=0 for x in ratios):
        raise ValueError("invalid full-model speedup")
    return {"geomean_speedup":statistics.geometric_mean(ratios),
            "worst_case":min(ratios)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--corpus",type=Path)
    p.add_argument("--work",type=Path,default=HERE/"work")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--depths",default="512,4096,32768")
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--reps",type=int,default=3)
    p.add_argument("--gpu-id",default="0")
    p.add_argument("--max-full-candidates",type=int,default=3)
    p.add_argument("--long-context",type=int,default=8704)
    a=p.parse_args()
    if not a.model.is_file() or (a.corpus and not a.corpus.is_file()):
        raise RuntimeError("missing local model or corpus")
    if not 1<=a.max_full_candidates<=3: raise ValueError("max full candidates 1..3")
    a.work=a.work.resolve(); a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,WORK_ROOT=str(a.work),RESULT_ROOT=str(a.out/"gpu"),GPU_ID=a.gpu_id)
    state={"profiles":{},"microbench":{},"full":{},"status":"INCOMPLETE"}
    def save():
        tmp=a.out/"state.tmp"
        tmp.write_text(json.dumps(state,indent=2)+"\n")
        tmp.replace(a.out/"state.json")
    def command(cmd,log):
        with log.open("w") as f:
            return subprocess.run(cmd,cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT).returncode==0
    def build(profile):
        profile_groups(profile)
        if profile in state["profiles"]: return state["profiles"][profile]=="GPU_PASS"
        state["profiles"][profile]="BUILDING"; save()
        if not command(["bash","build.sh",profile],a.out/(profile+"-build.log")):
            state["profiles"][profile]="BUILD_FAILED";save();return False
        if not command(["bash","gpu_test.sh",profile],a.out/(profile+"-gpu.log")):
            state["profiles"][profile]="GPU_TEST_FAILED";save();return False
        state["profiles"][profile]="GPU_PASS";save();return True
    def get_perf(profile,group):
        return perf_rows((a.out/"gpu"/profile/(group+"-perf.log")).read_text(),group)
    if not build("baseline"):
        raise RuntimeError("baseline failed; no performance comparison")
    for profile,group in (("w2","quant"),("w8","quant"),("r2","quant"),
                          ("r4","quant"),("pf","quant"),("lid2","indexer"),
                          ("lid64","indexer"),("tk","topk")):
        if build(profile):
            try: state["microbench"][profile]=score(get_perf("baseline",group),get_perf(profile,group),group)
            except (ValueError,RuntimeError) as e: state["microbench"][profile]={"error":str(e)}
        save()
    def best(profiles):
        ok=[p for p in profiles if "geomean_speedup" in state["microbench"].get(p,{})
            and eligible(state["microbench"][p])]
        return max(ok,key=lambda p:state["microbench"][p]["geomean_speedup"]) if ok else None
    tile=best(["w2","w8","r2","r4"])
    mm=best(["w2","w8","r2","r4","pf"])
    if tile and best(["pf"]):
        combo="pf+"+tile
        if build(combo):
            state["microbench"][combo]=score(get_perf("baseline","quant"),get_perf(combo,"quant"),"quant")
            mm=best(["w2","w8","r2","r4","pf",combo])
    lid=best(["lid2","lid64"]); tk=best(["tk"])
    kernels="+".join(x for x in (mm,lid,tk) if x)
    graph="dsa+gate+hc"
    combined=graph+("+"+kernels if kernels else "")
    state["selected_kernel_screen"]={"mmvq":mm,"indexer":lid,"topk":tk};save()
    # Compare combined and graph-only, plus kernels-only if distinct.
    finalists=list(dict.fromkeys([combined,graph]+([kernels] if kernels else ["hc"])))
    for profile in finalists[:a.max_full_candidates]:
        if not build(profile):continue
        out=a.out/("abba-"+profile)
        # Separate untimed scheduler placement diagnosis for this candidate.
        audit=a.out/("placement-"+profile)
        flags=["--model",str(a.model.resolve()),"--candidate",profile,"--work",str(a.work)]
        if not command(["python3","bench.py",*flags,"--profile-only","--audit-profile","candidate",
                        "--depths","8192","--out",str(audit)],a.out/(profile+"-placement.log")):
            state["full"][profile]={"status":"PLACEMENT_RUN_FAILED"};save();continue
        if not command(["python3","audit_log.py",str(audit/f"0-{profile}.log")],a.out/(profile+"-audit.log")):
            state["full"][profile]={"status":"HEAVY_CPU_FALLBACK"};save();continue
        if not command(["python3","bench.py",*flags,"--depths",a.depths,
                        "--tokens",str(a.tokens),"--reps",str(a.reps),"--out",str(out)],
                       a.out/(profile+"-abba.log")):
            state["full"][profile]={"status":"BENCH_FAILED"};save();continue
        s=full_score(json.loads((out/"comparison.json").read_text()))
        state["full"][profile]=dict(s,status="MEASURED");save()
    winners=sorted((p for p,s in state["full"].items() if s["status"]=="MEASURED"
                    and s["geomean_speedup"]>=1.03 and s["worst_case"]>=0.97),
                   key=lambda p:state["full"][p]["geomean_speedup"],reverse=True)
    if not winners:
        state["status"]="KEEP_BASELINE";save();return
    if not a.corpus:
        state.update(status="PROVISIONAL_NO_LOGIT_GATE",provisional=winners[0]);save();return
    for candidate in winners:
        try:
            q=evaluate(a.model,a.corpus,a.work,a.out/("quality-"+candidate),"baseline",candidate,
                       long_context=a.long_context)
        except (RuntimeError,ValueError,subprocess.CalledProcessError) as e:
            state["full"][candidate]["quality_failure"]=str(e);save();continue
        state.update(status="MEASURED_AND_LOGIT_GATED",winner=candidate)
        state["full"][candidate]["quality"]=q;save();return
    state["status"]="KEEP_BASELINE_QUALITY_REJECTED";save()


if __name__=="__main__":
    main()
