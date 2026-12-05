#!/usr/bin/env python3
"""Create deterministic overlays on Tencent's recommended source commit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "source_manifest.json").read_text())
MMVQ = {"w2", "w8", "r2", "r4"}
LID = {"lid2", "lid64"}
ALLOWED = {"hc", "dsa", "pf", "tk", "gate"} | MMVQ | LID


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def profile_groups(profile):
    groups = [] if profile == "baseline" else profile.split("+")
    if (not set(groups) <= ALLOWED or len(groups) != len(set(groups))
            or len(MMVQ & set(groups)) > 1 or len(LID & set(groups)) > 1):
        raise ValueError("invalid profile (one MMVQ and one LID candidate maximum)")
    return ["tests", *sorted(groups)]


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def expected(root, profile):
    if git(root, "rev-parse", "HEAD").decode().strip() != SPEC["source_commit"]:
        raise RuntimeError("wrong pinned source")
    pending = {}
    for group in profile_groups(profile):
        for entry in SPEC["patches"][group]:
            path = entry["path"]
            if path not in pending:
                raw = git(root, "show", SPEC["source_commit"]+":"+path)
                if blob(raw) != SPEC["blobs"][path]:
                    raise RuntimeError("blob hash mismatch: "+path)
                pending[path] = raw.decode("utf-8")
            for old,new in entry["edits"]:
                if pending[path].count(old) != 1:
                    raise RuntimeError("missing/nonunique anchor: "+path)
                pending[path] = pending[path].replace(old,new,1)
    for name in ("test-hy4-hc-parity.cpp", "test-hy4-dsa-parity.cpp"):
        pending["tests/"+name] = (HERE/name).read_text()
    return pending


def verify(root, pending):
    tracked = git(root,"diff","--name-only","-z","HEAD").decode().split("\0")
    untracked = git(root,"ls-files","--others","--exclude-standard","-z").decode().split("\0")
    changed = set(tracked+untracked)-{""}
    if changed != set(pending) or git(root,"diff","--cached","--name-only"):
        raise RuntimeError(f"unexpected source changes: extra={changed-set(pending)}, missing={set(pending)-changed}")
    for name,data in pending.items():
        p=root/name
        if p.is_symlink() or p.read_bytes()!=data.encode("utf-8"):
            raise RuntimeError("overlay drift: "+name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--profile", default="baseline")
    p.add_argument("--verify", action="store_true")
    a=p.parse_args()
    root=a.source.resolve()
    pending=expected(root,a.profile)
    if a.verify:
        verify(root,pending)
    else:
        if git(root,"status","--porcelain","--untracked-files=all"):
            raise RuntimeError("refusing dirty source")
        for name,data in pending.items():
            path=root/name
            if path.is_symlink():
                raise RuntimeError("refusing symlink")
            if name in ("tests/test-hy4-hc-parity.cpp", "tests/test-hy4-dsa-parity.cpp") and path.exists():
                raise RuntimeError("refusing existing test")
        for name,data in pending.items():
            (root/name).write_bytes(data.encode("utf-8"))
        verify(root,pending)
    print(f"HY4_LLAMA_OVERLAY=PASS profile={a.profile} files={len(pending)}")


if __name__=="__main__":
    main()
