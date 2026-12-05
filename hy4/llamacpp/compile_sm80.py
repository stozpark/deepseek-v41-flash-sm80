#!/usr/bin/env python3
"""Compile exact patched CUDA translation units without GPU access.

CMake config supplies the real upstream include paths/defines. No fake
headers, syntax-only substitute, or PTX-only architecture. Collect ptxas
resource diagnostics and inspect the ELF cubins for SM80 machine code.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess


def main():
    p=argparse.ArgumentParser()
    p.add_argument("build",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--files",default="mmvq.cu,lightning-indexer.cu,dsv4-hc.cu")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    entries=json.loads((a.build/"compile_commands.json").read_text())
    names=a.files.split(",")
    for name in names:
        found=[e for e in entries if Path(e["file"]).name==name and
               "ggml-cuda" in e["file"]]
        if len(found)!=1:
            raise RuntimeError(f"expected unique actual CMake command: {name}")
        e=found[0]
        cmd=e.get("arguments") or shlex.split(e["command"])
        if not any("nvcc" in Path(s).name for s in cmd[:3]):
            raise RuntimeError("not a native nvcc compile")
        if not any("sm_80" in s for s in cmd):
            raise RuntimeError("SM80 machine code not requested")
        if "-o" not in cmd:
            raise RuntimeError("missing object output")
        obj=(a.out/(name+".o")).resolve()
        cmd[cmd.index("-o")+1]=str(obj)
        cmd += ["-Xptxas=-v"]
        (a.out/(name+".command.json")).write_text(json.dumps(cmd,indent=2))
        with (a.out/(name+".compile.log")).open("w") as f:
            result=subprocess.run(cmd,cwd=e["directory"],stdout=f,
                                  stderr=subprocess.STDOUT)
        if result.returncode:
            print((a.out/(name+".compile.log")).read_text(errors="replace")[-20000:])
            raise RuntimeError(f"CUDA compilation failed: {name}")
        elf=subprocess.check_output(["cuobjdump","--list-elf",str(obj)],text=True)
        if not re.search(r"sm_80",elf):
            raise RuntimeError(f"no SM80 cubin: {name}")
        (a.out/(name+".elf.txt")).write_text(elf)
        stats=subprocess.check_output(["cuobjdump","--dump-resource-usage",str(obj)],text=True)
        (a.out/(name+".resources.txt")).write_text(stats)
        print("HY4_SM80_NATIVE_COMPILE=PASS",name,"bytes",obj.stat().st_size,flush=True)


if __name__=="__main__":
    main()
