"""Decision-support dashboard for planners.

Run: streamlit run app.py
A planner chooses van capacity, a safety buffer and how variable demand is,
then sees the routes, the distance and how often a van would run out.
"""
import copy

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.problem import load_problem, total_distance, route_load
from src.baseline import nearest_neighbour
from src.annealing import simulated_annealing
from src.simulate import evaluate_plan

st.set_page_config(page_title="Manchester delivery planner", layout="wide")
st.title("Manchester delivery route planner")
st.caption("Capacitated vehicle routing with simulated annealing, tested against variable demand.")

with st.sidebar:
    capacity = st.slider("Van capacity (units)", 40, 200, 100, 10)
    buffer = st.slider("Safety buffer (% of capacity kept free)", 0, 30, 10, 5)
    variability = st.slider("Demand variability (+/- %)", 0, 40, 20, 5)
    iterations = st.select_slider("Search effort (iterations)", [2000, 10000, 30000], 10000)


@st.cache_data
def plan(capacity, buffer, iterations):
    problem = load_problem(capacity=capacity)
    planning = copy.deepcopy(problem)
    planning.capacity = capacity * (1 - buffer / 100)
    greedy = nearest_neighbour(planning)
    best, _ = simulated_annealing(planning, greedy, iterations=iterations, seed=0)
    return problem, greedy, best


problem, greedy, best = plan(capacity, buffer, iterations)
stats = evaluate_plan(problem, best, n_days=500, variability=variability / 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Planned distance", f"{total_distance(problem, best):.0f} km",
          f"{total_distance(problem, best) - total_distance(problem, greedy):.0f} km vs greedy")
c2.metric("Vans needed", len(best))
c3.metric("Average actual distance", f"{stats['mean_km']:.0f} km")
c4.metric("Days a van runs out", f"{stats['failure_rate']:.0%}")

left, right = st.columns([3, 2])
with left:
    fig, ax = plt.subplots(figsize=(7, 6))
    lat, lon = problem.coords[:, 0], problem.coords[:, 1]
    for r in best:
        seq = [0] + r + [0]
        ax.plot(lon[seq], lat[seq], "-o", ms=4)
    ax.plot(lon[0], lat[0], "ks", ms=10)
    for i, name in enumerate(problem.names):
        ax.annotate(name.split(" (")[0], (lon[i], lat[i]), fontsize=7)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    st.pyplot(fig)
with right:
    rows = [{"Van": i + 1, "Stops": " > ".join(problem.names[c] for c in r),
             "Load": f"{route_load(problem, r):.0f}/{capacity}"} for i, r in enumerate(best)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

st.info("Raise the safety buffer to see the trade-off: a little more distance, "
        "fewer days when a van runs out mid-route.")
