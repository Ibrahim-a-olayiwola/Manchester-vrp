"""Problem definition for a small Capacitated Vehicle Routing Problem (CVRP).

A single depot serves customer sites across Greater Manchester. Each van has a
fixed capacity, each site has a demand, and every site must be visited exactly
once. The goal is to minimise total distance travelled.

A solution is a list of routes. Each route is a list of customer ids, and every
route implicitly starts and ends at the depot (id 0).
"""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two points on the Earth."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class Problem:
    names: list
    coords: np.ndarray      # shape (n, 2): lat, lon. Row 0 is the depot.
    demand: np.ndarray      # shape (n,). demand[0] = 0 for the depot.
    capacity: float
    dist: np.ndarray        # shape (n, n) distance matrix in km

    @property
    def customers(self):
        return list(range(1, len(self.names)))


def load_problem(path="data/sites.csv", capacity=100, seed=42, road_factor=1.3):
    """Load sites and create demands.

    road_factor scales straight-line distance to approximate road distance.
    Swap in real road distances (e.g. from OSRM) later for more realism.
    """
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    assert df.loc[0, "is_depot"] == 1, "Row 0 must be the depot"
    rng = np.random.default_rng(seed)
    demand = rng.integers(10, 35, size=len(df)).astype(float)
    demand[0] = 0.0
    coords = df[["lat", "lon"]].to_numpy()
    n = len(df)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = road_factor * haversine_km(*coords[i], *coords[j])
    return Problem(df["name"].tolist(), coords, demand, float(capacity), dist)


def route_distance(problem, route):
    if not route:
        return 0.0
    d = problem.dist
    total = d[0, route[0]] + d[route[-1], 0]
    for a, b in zip(route, route[1:]):
        total += d[a, b]
    return total


def total_distance(problem, routes):
    return sum(route_distance(problem, r) for r in routes)


def route_load(problem, route):
    return float(sum(problem.demand[c] for c in route))


def is_feasible(problem, routes):
    """Every customer visited exactly once and no van over capacity."""
    visited = sorted(c for r in routes for c in r)
    if visited != problem.customers:
        return False
    return all(route_load(problem, r) <= problem.capacity + 1e-9 for r in routes)
