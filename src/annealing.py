"""Simulated annealing metaheuristic for the CVRP.

Starting from the greedy solution, repeatedly make a small random change (a
"move") and decide whether to keep it:
  - always keep a move that shortens total distance;
  - sometimes keep a move that makes it worse, with probability
    exp(-increase / temperature).
Accepting some worse moves early on lets the search escape local optima. The
temperature cools over time, so the search settles into a good solution.

Moves used (all keep the solution feasible):
  relocate: move one customer to another position, in the same or another route
  swap:     exchange two customers between two routes
  two_opt:  reverse a segment inside one route to remove crossing paths
"""
import copy
import math
import random

from .problem import Problem, total_distance, route_load


def _relocate(problem, routes, rng):
    src = rng.randrange(len(routes))
    if not routes[src]:
        return None
    i = rng.randrange(len(routes[src]))
    cust = routes[src][i]
    dst = rng.randrange(len(routes))
    if dst != src and route_load(problem, routes[dst]) + problem.demand[cust] > problem.capacity:
        return None
    new = copy.deepcopy(routes)
    new[src].pop(i)
    j = rng.randrange(len(new[dst]) + 1)
    new[dst].insert(j, cust)
    return [r for r in new if r]


def _swap(problem, routes, rng):
    if len(routes) < 2:
        return None
    a, b = rng.sample(range(len(routes)), 2)
    if not routes[a] or not routes[b]:
        return None
    i, j = rng.randrange(len(routes[a])), rng.randrange(len(routes[b]))
    ca, cb = routes[a][i], routes[b][j]
    load_a = route_load(problem, routes[a]) - problem.demand[ca] + problem.demand[cb]
    load_b = route_load(problem, routes[b]) - problem.demand[cb] + problem.demand[ca]
    if load_a > problem.capacity or load_b > problem.capacity:
        return None
    new = copy.deepcopy(routes)
    new[a][i], new[b][j] = cb, ca
    return new


def _two_opt(problem, routes, rng):
    r = rng.randrange(len(routes))
    if len(routes[r]) < 3:
        return None
    i, j = sorted(rng.sample(range(len(routes[r])), 2))
    new = copy.deepcopy(routes)
    new[r][i:j + 1] = reversed(new[r][i:j + 1])
    return new


MOVES = [_relocate, _swap, _two_opt]


def simulated_annealing(problem: Problem, start_routes, iterations=20000,
                        start_temp=10.0, end_temp=0.01, seed=0):
    rng = random.Random(seed)
    current = copy.deepcopy(start_routes)
    cur_cost = total_distance(problem, current)
    best, best_cost = copy.deepcopy(current), cur_cost
    history = []
    cooling = (end_temp / start_temp) ** (1.0 / iterations)
    temp = start_temp
    for it in range(iterations):
        cand = rng.choice(MOVES)(problem, current, rng)
        if cand is not None:
            cost = total_distance(problem, cand)
            delta = cost - cur_cost
            if delta < 0 or rng.random() < math.exp(-delta / temp):
                current, cur_cost = cand, cost
                if cost < best_cost:
                    best, best_cost = copy.deepcopy(cand), cost
        temp *= cooling
        if it % 200 == 0:
            history.append((it, best_cost))
    return best, history
