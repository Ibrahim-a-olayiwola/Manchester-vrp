import copy

from src.problem import load_problem, is_feasible, total_distance
from src.baseline import nearest_neighbour
from src.annealing import simulated_annealing
from src.simulate import simulate_day


def test_greedy_is_feasible():
    p = load_problem()
    assert is_feasible(p, nearest_neighbour(p))


def test_annealing_is_feasible_and_no_worse_than_start():
    p = load_problem()
    start = nearest_neighbour(p)
    best, _ = simulated_annealing(p, start, iterations=3000, seed=1)
    assert is_feasible(p, best)
    assert total_distance(p, best) <= total_distance(p, start) + 1e-9


def test_capacity_is_respected_when_tight():
    p = load_problem(capacity=40)
    best, _ = simulated_annealing(p, nearest_neighbour(p), iterations=2000, seed=2)
    assert is_feasible(p, best)


def test_simulation_matches_plan_when_demand_is_exact():
    p = load_problem()
    routes = nearest_neighbour(p)
    km, failed = simulate_day(p, routes, copy.deepcopy(p.demand))
    assert not failed
    assert abs(km - total_distance(p, routes)) < 1e-9
