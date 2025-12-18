# run_astar.py
import heapq
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx

from Data import (
    stances_route1, stances_route2,
    edges_route1, edges_route2,
    build_graph, node_cost,
    make_height_heuristic
)

def astar(graph: Dict[str, List[Tuple[str, float]]],
          stances: Dict[str, "Stance"],
          start: str,
          goal: str,
          heuristic) -> Tuple[List[str], float, int]:
    g = {node: float("inf") for node in graph}
    g[start] = 0.0
    prev = {node: None for node in graph}

    pq: List[Tuple[float, float, str]] = [
        (heuristic(start), 0.0, start)
    ]
    expanded = 0

    while pq:
        f, g_u, u = heapq.heappop(pq)
        if g_u > g[u]:
            continue
        expanded += 1
        if u == goal:
            break

        for v, lambda_step in graph[u]:
            w = lambda_step ** 2
            tentative_g = g_u + w
            if tentative_g < g[v]:
                g[v] = tentative_g
                prev[v] = u
                heapq.heappush(pq, (tentative_g + heuristic(v), tentative_g, v))

    if g[goal] == float("inf"):
        return [], float("inf"), expanded

    path: List[str] = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path, g[goal], expanded


def plot_graph(stances, edges, title: str, highlight_path=None):
    graph = build_graph(stances, edges)

    G = nx.DiGraph()
    for u, neighbours in graph.items():
        for v, lambda_step in neighbours:
            G.add_edge(u, v, weight=round(lambda_step, 2))

    pos = nx.spring_layout(G, seed=0)

    nx.draw(G, pos, with_labels=True, node_size=800, font_size=8)

    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)

    if highlight_path:
        path_edges = list(zip(highlight_path, highlight_path[1:]))
        nx.draw_networkx_edges(
            G, pos,
            edgelist=path_edges,
            width=3,
            edge_color="green",   # fx grøn for A*
        )

    plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ---------- RUTE 1 ----------
    graph1 = build_graph(stances_route1, edges_route1)
    h1 = make_height_heuristic(stances_route1, goal_id="S10", scale=0.1)
    path1, cost_sq1, exp1 = astar(graph1, stances_route1, "S1", "S10", h1)
    lam_route1 = node_cost(stances_route1["S1"]) + cost_sq1

    print("Rute 1 – A*")
    print("Bedste sti:", path1)
    print("λ_route:", lam_route1)
    print("Udvidede noder:", exp1)

    plot_graph(stances_route1, edges_route1,
               title="A* – stance-graf for rute 1",
               highlight_path=path1)

    # ---------- RUTE 2 ----------
    graph2 = build_graph(stances_route2, edges_route2)
    h2 = make_height_heuristic(stances_route2, goal_id="T9", scale=0.1)
    path2, cost_sq2, exp2 = astar(graph2, stances_route2, "T1", "T9", h2)
    lam_route2 = node_cost(stances_route2["T1"]) + cost_sq2

    print("\nRute 2 – A*")
    print("Bedste sti:", path2)
    print("λ_route:", lam_route2)
    print("Udvidede noder:", exp2)

    plot_graph(stances_route2, edges_route2,
               title="A* – stance-graf for rute 2",
               highlight_path=path2)
