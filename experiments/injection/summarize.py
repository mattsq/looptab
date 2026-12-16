"""Summarize the two PR #45 sweeps at matched depths from their raw JSON records."""

import argparse
import csv
import json
import math
from pathlib import Path

from looptab.eval.metrics import delta_report

# One-sided 95% Student t quantile for eight paired seeds (df = 7).
T95_7 = 1.894578605061305


def summarize(path: Path):
    record = json.loads(path.read_text(encoding="utf8"))
    cfg = record["config"]
    task = cfg["task"]["name"]
    if task not in ("sudoku", "nested_converge") or record["seeds"] != list(range(8)):
        raise ValueError("Expected a full PR #45 run on seeds 0-7")
    sudoku = task == "sudoku"
    margin, primary = (0.016, "accuracy") if sudoku else (0.033, "exact_match")
    depths = cfg["extrapolation"]["R_values"] if sudoku else [8]
    rows, bounds = [], []
    for point in record["points"]:
        if [s["seed"] for s in point["seeds"]] != record["seeds"]:
            raise ValueError("Inconsistent seed order")
        for depth in depths:
            for metric in ("accuracy", "exact_match"):
                if sudoku:
                    cell = point["extrapolation"]["0"][str(depth)]
                    scores = {a["label"]: cell[a["label"]][metric + "_per_seed"]
                              for a in cfg["arms"]}
                else:
                    scores = {a["label"]: [s[a["label"]][metric] for s in point["seeds"]]
                              for a in cfg["arms"]}
                if any(len(x) != 8 or any(not 0 <= v <= 1 for v in x) for x in scores.values()):
                    raise ValueError("Missing or invalid per-seed measurements")
                for a, b in cfg["deltas"]:
                    d = delta_report(scores[a], scores[b], label=metric)
                    sign = d["sign_test"]
                    row = dict(config=point["label"], R_test=depth, metric=metric,
                               delta=f"{a}-{b}", mean_a=d["recurrent_mean"],
                               mean_b=d["control_mean"], delta_mean=d["delta_mean"],
                               delta_std=d["delta_std"], sign_pos=sign["n_pos"],
                               sign_neg=sign["n_neg"], sign_zero=sign["n_zero"],
                               sign_p=sign["p_value"],
                               sign_p_robust=d["sign_test_robust"]["p_value"],
                               margin="", lower_95="")
                    if (a, b, depth, metric) == ("trm_add", "strm_norates", 8, primary):
                        lower = d["delta_mean"] - T95_7 * d["delta_std"] / math.sqrt(8)
                        row.update(margin=margin, lower_95=lower)
                        bounds.append((lower, sign["n_neg"]))
                    row.update({f"delta_seed_{i}": x for i, x in enumerate(d["delta_per_seed"])})
                    rows.append(row)
    if len(bounds) != 2:
        raise ValueError("Both pre-registered non-inferiority comparisons are required")
    if any(n == 8 for _, n in bounds):
        verdict = "not closed"
    elif all(lower > -margin for lower, _ in bounds):
        verdict = "closed"
    else:
        verdict = "inconclusive"
    out = path.with_name(path.stem + "_paired.csv")
    with out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out} ({len(rows)} rows), {primary} gap {verdict}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    for path in parser.parse_args().records:
        summarize(path)
