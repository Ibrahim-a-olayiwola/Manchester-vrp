"""Greedy baseline: nearest-neighbour route construction.

Start a van at the depot, repeatedly drive to the nearest unvisited site that
still fits in the van, and return to the depot when nothing else fits. Fast and
simple, but short-sighted, which is why it is used as the benchmark to beat.
"""
from .problem import Problem


def nearest_neighbour(problem: Problem):
    unvisited = set(problem.customers)
    routes = []
    while unvisited:
        route, load, current = [], 0.0, 0
        while True:
            fits = [c for c in unvisited if load + problem.demand[c] <= problem.capacity]
            if not fits:
                break
            nxt = min(fits, key=lambda c: problem.dist[current, c])
            route.append(nxt)
            load += problem.demand[nxt]
            unvisited.remove(nxt)
            current = nxt
        if not route:
            raise ValueError("A single site's demand exceeds van capacity")
        routes.append(route)
    return routes
