"""Score a harness checklist against required checks (coverage %)."""
from __future__ import annotations
import sys
def score(checklist: str, required: list[str]) -> dict[str, object]:
    low = checklist.lower()
    hit = [r for r in required if r.lower() in low]
    return {"coverage": round(100*len(hit)/max(1,len(required))), "hit": hit,
            "missing": [r for r in required if r not in hit]}
if __name__ == "__main__":
    req = sys.argv[2].split(",")
    print(score(open(sys.argv[1]).read(), req))
