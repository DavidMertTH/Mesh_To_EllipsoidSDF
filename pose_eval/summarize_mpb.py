"""Print the rows of out/<run>/multi_pose_base_ab<tag>.jsonl as a table (mean over seeds)."""
import json
import sys
from collections import defaultdict

from common import OUT_ROOT

run, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
rows = [json.loads(l) for l in open(OUT_ROOT / run / f"multi_pose_base_ab{tag}.jsonl", encoding="utf-8")]
groups = defaultdict(list)
for r in rows:
    groups[(r["variant"], r["split"])].append(r)
keys = ("bind", "random", "clips")
print(f"{'variant':16s} {'split':>5s} {'N':>4s} {'seeds':>5s} | rigid " + " ".join(f"{k:>7s}" for k in keys)
      + " | function " + " ".join(f"{k:>7s}" for k in keys) + "  p95rnd  base_s  fit_s")
for (variant, split), rs in groups.items():
    def m(part, k):
        vals = [r[part].get(k) for r in rs if r[part].get(k) is not None]
        return sum(vals) / len(vals) if vals else float("nan")
    print(f"{variant:16s} {split:5d} {rs[0]['final_primitives']:4d} {len(rs):5d} | rigid "
          + " ".join(f"{m('rigid', k):7.4f}" for k in keys) + " | function "
          + " ".join(f"{m('function', k):7.4f}" for k in keys)
          + f"  {m('function', 'random_p95'):6.3f}  {rs[0]['base_seconds']:6.1f} {sum(r['fit_seconds'] for r in rs) / len(rs):6.1f}")
