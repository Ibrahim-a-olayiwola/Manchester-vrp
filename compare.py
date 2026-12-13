"""Run every method on the same problem and save a results table and plots.

Simulated annealing is random, so a single run is partly luck. Every random
method is therefore run over several seeds and reported as mean +/- standard
deviation, plus the best run.

Usage: python compare.py            (OR-Tools benchmark runs if installed)
"""
import copy
import json
import os
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.problem import load_problem, total_distance, is_feasible
from src.baseline import nearest_neighbour
from src.annealing import simulated_annealing
from src.simulate import evaluate_plan

os.makedirs("results", exist_ok=True)
CAPACITY = 100
SEEDS = range(10)
ITERATIONS = 30000
problem = load_problem(capacity=CAPACITY)


def summary(values):
    return {"mean": round(st.mean(values), 1), "sd": round(st.stdev(values), 1),
            "best": round(min(values), 1), "worst": round(max(values), 1)}


# --- Method comparison -------------------------------------------------------
results = {}
t = time.time()
greedy = nearest_neighbour(problem)
assert is_feasible(problem, greedy)
results["Greedy (nearest neighbour)"] = {"km": round(total_distance(problem, greedy), 1),
                                         "vans": len(greedy), "seconds": round(time.time() - t, 2)}

sa_runs, sa_km, history = [], [], None
t = time.time()
for s in SEEDS:
    plan, hist = simulated_annealing(problem, greedy, iterations=ITERATIONS, seed=s)
    assert is_feasible(problem, plan)
    sa_runs.append(plan)
    sa_km.append(total_distance(problem, plan))
    history = history or hist
best_sa = sa_runs[sa_km.index(min(sa_km))]
results["Simulated annealing"] = {"km": summary(sa_km), "vans": len(best_sa),
                                  "seconds_per_run": round((time.time() - t) / len(SEEDS), 2)}

ort = None
try:
    from src.ortools_solver import solve_ortools
    t = time.time()
    ort = solve_ortools(problem, time_limit_s=10)
    assert is_feasible(problem, ort)
    results["OR-Tools (guided local search)"] = {"km": round(total_distance(problem, ort), 1),
                                                 "vans": len(ort), "seconds": round(time.time() - t, 2)}
except ImportError:
    print("OR-Tools not installed: skipping benchmark (pip install ortools)")

# --- Robustness: plan with a capacity buffer, test against varying demand ------
robust = {}
for buffer in [0.0, 0.10, 0.20]:
    planning = copy.deepcopy(problem)
    planning.capacity = CAPACITY * (1 - buffer)
    planned, actual, runout, vans = [], [], [], []
    for s in SEEDS:
        plan, _ = simulated_annealing(planning, nearest_neighbour(planning), iterations=ITERATIONS, seed=s)
        stats = evaluate_plan(problem, plan, n_days=1000, variability=0.2, seed=1)
        planned.append(total_distance(problem, plan))
        actual.append(stats["mean_km"])
        runout.append(stats["failure_rate"] * 100)
        vans.append(len(plan))
    robust[f"{int(buffer * 100)}% buffer"] = {"planned_km": summary(planned), "actual_km": summary(actual),
                                              "runout_days_pct": summary(runout), "vans": max(set(vans), key=vans.count)}

with open("results/results.json", "w") as f:
    json.dump({"seeds": len(SEEDS), "iterations": ITERATIONS, "methods": results, "robustness": robust}, f, indent=2)

# --- Print ---------------------------------------------------------------------
print(f"\nMethod comparison ({len(SEEDS)} seeds for simulated annealing)")
g = results["Greedy (nearest neighbour)"]
print(f"  {'Greedy (nearest neighbour)':32s} {g['km']:7.1f} km")
k = results["Simulated annealing"]["km"]
print(f"  {'Simulated annealing':32s} {k['mean']:7.1f} km +/- {k['sd']} (best {k['best']}, worst {k['worst']})")
if ort:
    o = results["OR-Tools (guided local search)"]
    print(f"  {'OR-Tools (guided local search)':32s} {o['km']:7.1f} km  ({o['seconds']}s)")
    print(f"  Simulated annealing (mean) is {100 * (k['mean'] - o['km']) / o['km']:.1f}% above OR-Tools; "
          f"best run {100 * (k['best'] - o['km']) / o['km']:.1f}% above")
print(f"  Simulated annealing (mean) is {100 * (g['km'] - k['mean']) / g['km']:.1f}% shorter than greedy")

print(f"\nRobustness under +/-20% demand variation (1,000 simulated days, {len(SEEDS)} seeds)")
for name, v in robust.items():
    print(f"  {name:12s} planned {v['planned_km']['mean']:6.1f} km | actual {v['actual_km']['mean']:6.1f} "
          f"+/- {v['actual_km']['sd']} km | days a van runs out {v['runout_days_pct']['mean']:5.1f}% | ~{v['vans']} vans")


# --- Plots -----------------------------------------------------------------------
def plot_routes(routes, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    lat, lon = problem.coords[:, 0], problem.coords[:, 1]
    for r in routes:
        seq = [0] + r + [0]
        ax.plot(lon[seq], lat[seq], "-o", ms=4)
    ax.plot(lon[0], lat[0], "ks", ms=10, label="Depot")
    for i, name in enumerate(problem.names):
        ax.annotate(name.split(" (")[0], (lon[i], lat[i]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{title}: {total_distance(problem, routes):.1f} km, {len(routes)} vans")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


plot_routes(greedy, "Greedy", "results/routes_greedy.png")
plot_routes(best_sa, "Simulated annealing (best of seeds)", "results/routes_annealing.png")
if ort:
    plot_routes(ort, "OR-Tools", "results/routes_ortools.png")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([h[0] for h in history], [h[1] for h in history])
ax.axhline(g["km"], ls="--", c="grey", label="Greedy start")
ax.set_xlabel("Iteration"); ax.set_ylabel("Best total distance (km)"); ax.set_title("Simulated annealing convergence (seed 0)")
ax.legend(); fig.tight_layout(); fig.savefig("results/convergence.png", dpi=150)
print("\nSaved results/ (results.json and plots)")