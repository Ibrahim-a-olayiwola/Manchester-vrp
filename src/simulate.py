"""Monte Carlo test of how robust a route plan is when demand varies.

Plans are made with forecast demand, but real demand on the day differs. For
each simulated day, demand at every site is drawn around its forecast. If a van
runs out of capacity part-way through its route, it must return to the depot to
refill before carrying on, which adds distance.

This shows the trade-off a planner faces: a tightly packed plan is shortest on
paper but fails more often; leaving a capacity buffer costs a little distance
but makes the plan more reliable.
"""
import numpy as np

from .problem import Problem


def simulate_day(problem: Problem, routes, demand):
    """Distance actually driven on one day, plus whether any van ran out."""
    d = problem.dist
    total, failed = 0.0, False
    for route in routes:
        load, current = 0.0, 0
        for c in route:
            if load + demand[c] > problem.capacity:
                failed = True
                total += d[current, 0]          # back to depot to refill
                current, load = 0, 0.0
            total += d[current, c]
            load += demand[c]
            current = c
        total += d[current, 0]
    return total, failed


def evaluate_plan(problem: Problem, routes, n_days=1000, variability=0.2, seed=1):
    """Run n_days simulated days. variability is the std dev as a share of forecast."""
    rng = np.random.default_rng(seed)
    km, fails = [], 0
    for _ in range(n_days):
        demand = np.clip(rng.normal(problem.demand, variability * problem.demand), 0, None)
        dist, failed = simulate_day(problem, routes, demand)
        km.append(dist)
        fails += failed
    km = np.array(km)
    return {"mean_km": float(km.mean()), "p95_km": float(np.percentile(km, 95)),
            "failure_rate": fails / n_days}
