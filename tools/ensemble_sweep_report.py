#!/usr/bin/env python
"""Print a summary table of results/ensemble_sweep.json."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data_path = root / "results" / "ensemble_sweep.json"
if "--json" in sys.argv:
    data_path = root / sys.argv[sys.argv.index("--json") + 1]
data = json.loads(data_path.read_text())


def show(stage, limit=None):
    rows = []
    for tag, rec in data.get(stage, {}).items():
        rows.append((rec["six"]["au_pro_mean"], tag, rec))
    rows.sort(key=lambda r: -r[0])
    print(f"== {stage} (n={len(rows)}) ==")
    for _, tag, rec in rows[:limit if limit else len(rows)]:
        s, sg = rec["six"], rec["single"]
        print(f"  {tag:34s} six={s['au_pro_mean']*100:.2f}% worst={s['au_pro_worst']*100:.2f}% "
              f"tiny={s['tiny_pro_mean']*100:.2f}% single={sg['au_pro_mean']*100:.2f}%")
    print()


limit = None
stages = ("stage_a", "stage_b", "stage_b_weighted", "stage_b_post", "stage_b_post2",
          "stage_b_post2_local", "stage_b_grid4", "stage_c1", "stage_c2", "stage_c2b")
if "--stage" in sys.argv:
    stages = (sys.argv[sys.argv.index("--stage") + 1],)
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
elif len(sys.argv) > 1:
    limit = int(sys.argv[1])

for stage in stages:
    if data.get(stage):
        show(stage, limit)
if data.get("stage_c2_summary"):
    print("stage_c2_summary:", data["stage_c2_summary"])
