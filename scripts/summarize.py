"""Collect results/*.metrics.json into one markdown table (results/summary.md)."""
import glob, json, os, sys

d = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for p in sorted(glob.glob(os.path.join(d, "*.metrics.json"))):
    m = json.load(open(p))
    rows.append((os.path.basename(p).replace(".metrics.json", ""), m))

cols = [("task_success_rate", "Task succ."), ("hard_constraint_satisfaction_rate", "Hard sat. (acted)"),
        ("mean_soft_utility", "Soft util."), ("clarify_rate", "Clarify"), ("abstain_rate", "Abstain"),
        ("mean_recall_at_k", "Recall@k"), ("mean_llm_calls", "LLM calls")]
fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
lines = ["| setting | n | " + " | ".join(c[1] for c in cols) + " |",
         "|---|---|" + "---|" * len(cols)]
for name, m in rows:
    lines.append(f"| {name} | {m['n']} | " + " | ".join(fmt(m.get(k)) for k, _ in cols) + " |")

buckets = sorted({b for _, m in rows for b in m.get("task_success_by_bucket", {})})
lines += ["", "**Task success by bucket**", "",
          "| setting | " + " | ".join(buckets) + " |", "|---|" + "---|" * len(buckets)]
for name, m in rows:
    lines.append(f"| {name} | " + " | ".join(fmt(m["task_success_by_bucket"].get(b)) for b in buckets) + " |")

ns = sorted({k for _, m in rows for k in m.get("task_success_by_n_constraints", {})}, key=int)
lines += ["", "**Task success by # constraints**", "",
          "| setting | " + " | ".join(ns) + " |", "|---|" + "---|" * len(ns)]
for name, m in rows:
    lines.append(f"| {name} | " + " | ".join(fmt(m["task_success_by_n_constraints"].get(k)) for k in ns) + " |")

out = "\n".join(lines)
open(os.path.join(d, "summary.md"), "w").write(out + "\n")
print(out)
