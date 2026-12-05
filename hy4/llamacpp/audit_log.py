"""Inspect actual GGML scheduler placement. Ignore ordinary CPU input work."""
import re
import sys
from pathlib import Path


def audit(text):
    nodes=[]
    for line in text.splitlines():
        m=re.search(r"node #\s*\d+\s*\(([^)]+)\):.*?\[\s*(CPU|CUDA\d+|NULL)\s+",line)
        if m:
            nodes.append((m[1].strip(),m[2],line))
    if not nodes:
        raise RuntimeError("no scheduler node assignments; run bench.py --profile-only")
    heavy=[x for x in nodes if x[1] in ("CPU","NULL") and
           re.search(r"MUL_MAT|LIGHTNING|FLASH_ATTN|DSV4_HC",x[0])]
    for x in heavy:
        print("HEAVY_NON_GPU",x[2])
    print("nodes",len(nodes),"heavy_non_gpu",len(heavy))
    return heavy


if __name__=="__main__":
    if audit(Path(sys.argv[1]).read_text(errors="replace")):
        raise SystemExit(2)
