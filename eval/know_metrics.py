"""Know test: constraint-extraction precision / recall / F1 against gold constraints.

A predicted constraint matches a gold one if type, value, strength and the presence/value
of the exception condition agree. Constraints the request overrides are excluded on both sides.

Usage: python eval/know_metrics.py --data data/v0/test.jsonl --log results/<tag>.log.jsonl
"""
import argparse, json, collections


def key(c):
    v = c["value"]
    v = tuple(sorted(v)) if isinstance(v, list) else v
    cond = (c.get("condition") or {}).get("value")
    return (c["type"], v, c["strength"], cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    cases = {json.loads(l)["case_id"]: json.loads(l) for l in open(args.data)}
    tp = fp = fn = 0
    per_type = collections.defaultdict(lambda: [0, 0, 0])
    know_ok = n = 0
    for l in open(args.log):
        log = json.loads(l)
        if "extracted" not in log:
            continue
        case = cases[log["case_id"]]
        gold = collections.Counter(key(c) for c in case["gold_constraints"] if not c.get("overridden_by_request"))
        pred = collections.Counter(key(c) for c in log["extracted"] if not c.get("overridden_by_request"))
        inter = gold & pred
        tp += sum(inter.values()); fp += sum((pred - inter).values()); fn += sum((gold - inter).values())
        for k, v in inter.items(): per_type[k[0]][0] += v
        for k, v in (pred - inter).items(): per_type[k[0]][1] += v
        for k, v in (gold - inter).items(): per_type[k[0]][2] += v
        n += 1; know_ok += (gold == pred)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); F = 2 * P * R / max(1e-9, P + R)
    out = {"n_cases": n, "precision": round(P, 3), "recall": round(R, 3), "f1": round(F, 3),
           "know_accuracy(exact set match)": round(know_ok / max(1, n), 3),
           "per_type_f1": {t: round(2 * a / max(1, 2 * a + b + c), 3) for t, (a, b, c) in sorted(per_type.items())}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
