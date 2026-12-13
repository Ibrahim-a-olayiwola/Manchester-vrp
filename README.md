# Manchester delivery route planner

Optimising delivery routes across Greater Manchester with a metaheuristic I implemented myself, benchmarked against Google OR-Tools, and tested for robustness when demand varies. A small Streamlit dashboard lets a planner explore the trade-offs.

## The problem

A depot in Trafford Park serves 26 sites across Greater Manchester. Each site needs a delivery of a certain size and each van has a fixed capacity. Every site must be visited exactly once, and the aim is to minimise the total distance driven. This is the **Capacitated Vehicle Routing Problem (CVRP)**, a simplified version of the routing problems faced in industrial distribution.

## Methods

| Method | What it does |
|---|---|
| **Greedy (nearest neighbour)** | Baseline. Each van drives to the nearest site that still fits until it is full. Fast but short-sighted. |
| **Simulated annealing** (`src/annealing.py`) | My own metaheuristic. Starts from the greedy plan and makes random moves (relocate a site, swap sites between vans, reverse part of a route with 2-opt). It always accepts improvements and sometimes accepts worse moves early on, to escape local optima, with a cooling temperature. Every move keeps the plan feasible. |
| **OR-Tools** (`src/ortools_solver.py`) | Industrial benchmark using guided local search, to check how close my implementation gets. |

## Results

Simulated annealing is random, so it was run with 10 different seeds and reported as an average with its spread. (A single run is partly luck: my result changed between machines until I tested across seeds.)

| Method | Total distance | Vans | Runtime |
|---|---|---|---|
| Greedy (nearest neighbour) | 394.8 km | 7 | <0.1 s |
| Simulated annealing (10 seeds) | **296.5 km** average, +/- 3.7 (best 289.3, worst 302.6) | 7 | ~0.3 s per run |
| OR-Tools (guided local search) | 289.3 km | 7 | 10 s limit |

- Simulated annealing is **24.9% shorter than the greedy baseline** on average.
- Its **best run matches OR-Tools exactly** (289.3 km), and on average it is within **2.5%** of the industrial solver, in a fraction of the time.

![Simulated annealing routes](results/routes_annealing.png)

## Robustness: what happens when demand changes?

Plans are built on forecast demand, but real demand varies. `src/simulate.py` runs 1,000 simulated days with demand varying by around 20%. If a van runs out mid-route, it returns to the depot to refill, adding distance. Each buffer setting was planned with 10 seeds.

| Capacity buffer when planning | Planned distance | Typical vans | Average actual distance | Days a van runs out |
|---|---|---|---|---|
| 0% (tightest plan) | 296.5 km | 7 | 330.7 km (+/- 9.6) | 85.2% |
| 10% | 324.0 km | 8 | 330.5 km (+/- 7.1) | 30.1% |
| 20% | 341.2 km | 9 | 341.9 km (+/- 3.6) | 2.9% |

**The key finding:** the shortest plan on paper is not the best plan in practice. A 10% capacity buffer cuts the days a van runs out from 85% to 30% **with no increase in actual distance**, because the refill detours it avoids cancel out its longer planned routes. A 20% buffer nearly eliminates run-outs for about 3% more distance. Which to choose depends on the cost of a failed delivery and of an extra van, which is a decision for the planner, so the dashboard exposes it.

## Decision-support dashboard

```bash
streamlit run app.py
```

Planners can change van capacity, the safety buffer and demand variability, and immediately see the routes, the vans needed, the expected distance and how often a van would run out.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q          # feasibility and capacity tests
python compare.py            # results table and plots in results/
streamlit run app.py         # dashboard
```

## Limitations and next steps

- **Distances** are straight-line distances multiplied by 1.3 to approximate roads. Next: real road distances and travel times from OSRM using OpenStreetMap data.
- **Locations** are approximate town-centre coordinates, and **demands** are synthetic (seeded for reproducibility).
- **Single-day problem.** The natural extension is the **Inventory Routing Problem**: deciding *when* to visit each site as well as in what order, based on each customer's stock level and usage rate, over several days.
- **Search:** results vary by seed (+/- 3.7 km), and the annealing usually converges well before 30,000 iterations. Restarts or adaptive operator selection could make it more consistent.
- **Time windows** and driver shift limits are not yet modelled.