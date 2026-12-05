"""Reject no-match or partial test-backend-ops results."""
import re
import sys
from pathlib import Path


def check(text):
    # Pinned test-backend-ops prints '<pass>/<total> tests passed' for backend.
    matches = re.findall(r"(\d+)\s*/\s*(\d+)\s+tests passed", text, re.I)
    if not matches or any(int(n)==0 or n!=m for n,m in matches):
        raise RuntimeError("missing or failing backend test summary")
    if re.search(r"\b(?:FAIL(?:ED)?|ERROR)\b",text,re.I):
        raise RuntimeError("backend test log contains failure")
    return matches


if __name__=="__main__":
    for f in sys.argv[1:]:
        print(f,check(Path(f).read_text(errors="replace")))
