#!/usr/bin/env python3
"""Analyze actual Nsight Systems cuda_gpu_kern_sum CSV, not guessed occupancy."""
import argparse
import csv
import io
import json
import re
from pathlib import Path


def category(name):
    s=name.lower()
    if re.search(r"lightning_indexer|lid_",s):return "indexer"
    if re.search(r"top_k|topk|argsort|radix_sort",s):return "topk"
    if re.search(r"flash_attn|fattn|attention",s):return "attention"
    if re.search(r"mul_mat_vec_q|mmvq|vec_dot_q",s):return "quant_decode"
    if re.search(r"mul_mat_q|mmq|gemm|gemv|cublas",s):return "matmul"
    if re.search(r"dsv4_hc|hy4_hc",s):return "hc"
    if re.search(r"nccl|allreduce|all_reduce",s):return "communication"
    if re.search(r"norm|rms_norm",s):return "norm"
    if re.search(r"rope",s):return "rope"
    return "other"


def number(x):
    return float(x.replace(",","").strip())


def parse(text):
    lines=text.splitlines()
    start=next((i for i,s in enumerate(lines) if "Total Time" in s and "Instances" in s and "Name" in s),None)
    if start is None: raise RuntimeError("not a CUDA GPU kernel summary")
    groups={}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        if not row.get("Name"):continue
        tk=next((k for k in row if k and k.startswith("Total Time")),None)
        if not tk:raise RuntimeError("missing GPU duration")
        scale=1 if "(ns)" in tk else 1000 if "(us)" in tk else 1000000 if "(ms)" in tk else None
        if scale is None:raise RuntimeError("unknown time unit")
        ns=number(row[tk])*scale
        count=int(number(row["Instances"]))
        if ns<0 or count<=0:raise RuntimeError("invalid summary row")
        g=groups.setdefault(category(row["Name"]),{"ns":0.0,"launches":0})
        g["ns"]+=ns;g["launches"]+=count
    total=sum(g["ns"] for g in groups.values())
    if total<=0:raise RuntimeError("empty GPU profile")
    return {k:dict(v,fraction=v["ns"]/total) for k,v in
            sorted(groups.items(),key=lambda x:x[1]["ns"],reverse=True)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    a=p.parse_args()
    print(json.dumps({"warning":"Aggregate GPU kernel duration, not wall time or critical-path latency; isolate decode in the capture before interpretation.",
                      "categories":parse(a.csv.read_text(errors="replace"))},indent=2))


if __name__=="__main__":
    main()
