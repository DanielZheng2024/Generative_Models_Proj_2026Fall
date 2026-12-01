"""Summarize paired CUDA Graph replay and eager latency on the held-out inputs."""
import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "stage_profile", HERE.parent / "heldout-stage-profile-v1" / "analyze_profile.py"
)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)
STAGES = ("s10_ms", "s11_ms", "s12_ms", "s13_ms")
FIELDS = ("wall_ms", "late_total_ms", *STAGES)


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    protocol = (HERE.parent / "heldout-budget-sweep-v1" / "protocol.json").read_bytes()
    plan = json.loads(protocol)
    data = json.loads((HERE / "measurements.json").read_text())
    assert data["protocol_sha256"] == hashlib.sha256(protocol).hexdigest()
    assert data["budgets"] == plan["budgets"]
    expected = {(name, seed) for name, _ in plan["prompts"] for seed in plan["seeds"]}
    occupancy = [json.loads(line) for line in (HERE / "occupancy.jsonl").read_text().splitlines()]
    pids = {int(p["pid"]) for row in occupancy for p in row["devices"][0]["compute_processes"]}
    assert pids == {data["pid"]}, pids
    buckets = defaultdict(list)
    export = []
    for r in data["rows"]:
        assert r["matches_prior"] and len(r["late_transformer_ms"]) == 4
        stages = r["late_transformer_ms"]
        row = {k: v for k, v in r.items() if k != "late_transformer_ms"}
        row.update(dict(zip(STAGES, stages)), late_total_ms=sum(stages))
        export.append(row)
        buckets[(r["method"], r["budget"], r["mode"], r["prompt"], r["seed"])].append(row)
    assert len(export) == len(expected) * 8 * data["repeats"]
    values = defaultdict(dict)
    for (method, budget, mode, prompt, seed), repeats in buckets.items():
        assert {r["repeat"] for r in repeats} == set(range(data["repeats"]))
        values[method, budget, mode][prompt, seed] = {
            k: float(np.median([r[k] for r in repeats])) for k in FIELDS
        }
    comparisons, stages = {}, []
    for method in ("original", "neighbor"):
        for budget in (100, 50):
            eager, graph = (values[method, budget, mode] for mode in ("eager", "graph"))
            assert set(eager) == set(graph) == expected
            totals = {}
            for mode, cases in (("eager", eager), ("graph", graph)):
                totals[mode] = {
                    k: dict(p50=float(np.median([r[k] for r in cases.values()])),
                            p90=float(np.quantile([r[k] for r in cases.values()], .9)))
                    for k in FIELDS
                }
            paired = profile.pair_delta(graph, eager, FIELDS)
            speedup = {k: float(np.median([eager[key][k]/graph[key][k] for key in expected]))
                       for k in ("wall_ms", "late_total_ms")}
            comparisons[f"{method}-{budget}"] = dict(mode_ms=totals, graph_minus_eager_ms=paired,
                                                       paired_median_speedup=speedup)
            for scale, stage in enumerate(STAGES, 10):
                stages.append(dict(method=method, budget=budget, scale=scale,
                                   spatial_tokens=data["budgets"][str(budget)][scale-10],
                                   eager_p50_ms=totals["eager"][stage]["p50"],
                                   graph_p50_ms=totals["graph"][stage]["p50"],
                                   delta_median_ms=paired[stage]["median"]))
    budgets = {}
    for budget in (100, 50):
        rows = [r for r in data["captures"] if r["budget"] == budget]
        assert len(rows) == len(plan["prompts"])
        assert all([i for i, _ in r["capture_per_scale_ms"]] == [10, 11, 12, 13] for r in rows)
        config = comparisons[f"original-{budget}"]
        cold = float(np.median([r["cold_graph_wall_ms"] for r in rows]))
        over = cold - config["mode_ms"]["graph"]["wall_ms"]["p50"]
        saved = -config["graph_minus_eager_ms"]["wall_ms"]["median"]
        budgets[budget] = dict(cold_graph_wall_p50_ms=cold,
                               capture_plus_side_warmup_p50_ms=float(np.median([
                                   sum(ms for _, ms in r["capture_per_scale_ms"]) for r in rows])),
                               indicative_images_to_amortize=math.ceil(over/saved) if saved > 0 else None,
                               graph_extra_live_gib_p50=float(np.median([
                                   r["graph_extra_live_bytes"] / 2**30 for r in rows])))
    budget_effect = {
        f"{method}-{mode}": profile.pair_delta(values[method, 50, mode], values[method, 100, mode], FIELDS)
        for method in ("original", "neighbor") for mode in ("eager", "graph")
    }
    write_csv("per-inference.csv", export)
    write_csv("stage-summary.csv", stages)
    output = dict(comparisons=comparisons, budget_50_minus_100_ms=budget_effect,
                  capture=budgets, verified_inferences=len(export),
                  peak_allocated_gib=data["peak_allocated"] / 2**30, peak_reserved_gib=data["peak_reserved"] / 2**30,
                  gpu=dict(samples=len(occupancy), pids=sorted(pids),
                           first=occupancy[0]["time"], last=occupancy[-1]["time"]))
    (HERE / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
