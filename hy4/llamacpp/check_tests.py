"""Reject no-match or partial test-backend-ops results."""
import re
import sys
from pathlib import Path


def clean(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def expected_cases():
    quant=[]
    for q in ("q4_K","q5_K","q6_K"):
        for n in (1,4,8):
            for m,k,b in ((2048,6144,1),(6144,2048,0)):
                quant.append(("MUL_MAT_ID",dict(type_a=q,type_b="f32",n_mats=16,
                    n_used=8,b=b,m=m,n=n,k=k,m_v=0,ids_offset=0,skip=0)))
        quant.append(("MUL_MAT_FUSION",dict(type=q,m=2048,n=1,k=6144,
                     use_id=1,n_mats=16,n_used=8,b=1,with_gate=1,skip=0)))
        quant.append(("MUL_MAT_ID",dict(type_a=q,type_b="f32",n_mats=16,
                     n_used=8,b=1,m=2049,n=1,k=6144,m_v=2056,ids_offset=1,skip=0)))
    hc=[(op,dict(n_embd=6144,n_tokens=n,**args))
        for n in (1,7,128) for op,args in
        (("DSV4_HC_PRE",dict(n_hc=4,gated=0)),
         ("DSV4_HC_POST",dict(identity=1,gated=0)))]
    lid=[("LIGHTNING_INDEXER",dict(hsk=128,nh=32,kv=k,nb=n,ns=1,nm=1,type_K=t))
         for k in (2049,8192,32768) for n in (1,8) for t in ("f16","q8_0","bf16")]
    topk=[("TOP_K",dict(type="f32",ne=f"[{n},{r},1,1]",k=2048,ties=t))
          for n in (8192,32768,131072) for r in (1,2) for t in (0,1)]
    return {"quant":quant,"hc":hc,"indexer":lid,"topk":topk}


def check_coverage(text,group,perf=False):
    """Do not accept a passing summary if any designated Hy4 case was skipped."""
    rows=[]
    for line in clean(text).splitlines():
        m=re.search(r"\b([A-Z0-9_]+)\((.*)\):\s*(.*)$",line)
        if not m:
            continue
        params=dict(re.findall(r"(?:^|,)([A-Za-z0-9_]+)=(\[[^\]]*\]|[^,]+)",m[2]))
        rows.append((m[1],params,m[3]))
    expected=expected_cases()[group]
    missing=[]
    for op,params in expected:
        hits=[result for name,actual,result in rows if name==op and
              all(actual.get(k)==str(v) for k,v in params.items())]
        # Every matching case must actually pass; unsupported is not a success.
        if not hits or not all(
            bool(re.search(r"\b[1-9]\d* runs\s*-\s*\d+(?:\.\d+)? us/run",x))
            if perf else x.strip()=="OK" for x in hits
        ):
            missing.append((op,params,hits))
    if missing:
        raise RuntimeError(f"{group} missing/failed Hy4 cases: {missing}")
    return len(expected)


def check(text):
    # Pinned test-backend-ops prints '<pass>/<total> tests passed' for backend.
    matches = re.findall(r"(\d+)\s*/\s*(\d+)\s+tests passed", text, re.I)
    if not matches or any(int(n)==0 or n!=m for n,m in matches):
        raise RuntimeError("missing or failing backend test summary")
    if re.search(r"\b(?:FAIL(?:ED)?|ERROR)\b",clean(text),re.I):
        raise RuntimeError("backend test log contains failure")
    return matches


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("log",type=Path)
    p.add_argument("--group",choices=expected_cases(),required=True)
    p.add_argument("--perf",action="store_true")
    a=p.parse_args()
    content=a.log.read_text(errors="replace")
    if not a.perf:
        check(content)
    print(f"HY4_TEST_COVERAGE=PASS group={a.group} perf={a.perf} cases={check_coverage(content,a.group,a.perf)}")
