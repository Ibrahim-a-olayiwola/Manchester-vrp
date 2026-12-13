"""Benchmark: solve the same CVRP with Google OR-Tools (guided local search).

Requires: pip install ortools
Used to check how close our own simulated annealing gets to an industrial solver.
"""
from .problem import Problem


def solve_ortools(problem: Problem, n_vehicles=None, time_limit_s=10):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = len(problem.names)
    if n_vehicles is None:
        n_vehicles = len(problem.customers)          # let the solver decide how many to use
    scale = 1000                                     # OR-Tools needs integers: work in metres
    dist = (problem.dist * scale).round().astype(int)
    demand = problem.demand.round().astype(int)

    manager = pywrapcp.RoutingIndexManager(n, n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(i, j):
        return int(dist[manager.IndexToNode(i), manager.IndexToNode(j)])

    def demand_cb(i):
        return int(demand[manager.IndexToNode(i)])

    transit = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    dem = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(dem, 0, [int(problem.capacity)] * n_vehicles, True, "Capacity")

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = time_limit_s

    solution = routing.SolveWithParameters(params)
    if solution is None:
        raise RuntimeError("OR-Tools found no solution")
    routes = []
    for v in range(n_vehicles):
        idx, route = routing.Start(v), []
        idx = solution.Value(routing.NextVar(idx))
        while not routing.IsEnd(idx):
            route.append(manager.IndexToNode(idx))
            idx = solution.Value(routing.NextVar(idx))
        if route:
            routes.append(route)
    return routes
