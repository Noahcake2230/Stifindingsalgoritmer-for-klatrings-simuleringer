# run_dijkstra.py
import heapq
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx

from Data import (
    stances_route1, stances_route2,
    edges_route1, edges_route2,
    build_graph, node_cost
)

def dijkstra(graph: Dict[str, List[Tuple[str, float]]],
             start: str,
             goal: str) -> Tuple[List[str], float, int]:
    dist = {node: float("inf") for node in graph}
    prev = {node: None for node in graph}
    dist[start] = 0.0
    expanded = 0

    pq: List[Tuple[float, str]] = [(0.0, start)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        expanded += 1
        if u == goal:
            break

        for v, lambda_step in graph[u]:
            w = lambda_step ** 2
            alt = d + w
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u
                heapq.heappush(pq, (alt, v))

    if dist[goal] == float("inf"):
        return [], float("inf"), expanded

    path: List[str] = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path, dist[goal], expanded


def plot_graph(stances, edges, title: str, highlight_path=None):
    """Tegn stances-grafen og markér evt. en sti."""
    graph = build_graph(stances, edges)

    G = nx.DiGraph()
    for u, neighbours in graph.items():
        for v, lambda_step in neighbours:
            G.add_edge(u, v, weight=round(lambda_step, 2))

    pos = nx.spring_layout(G, seed=0)  # layout til noder

    nx.draw(G, pos, with_labels=True, node_size=800, font_size=8)

    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)

    if highlight_path:
        path_edges = list(zip(highlight_path, highlight_path[1:]))
        nx.draw_networkx_edges(
            G, pos,
            edgelist=path_edges,
            width=3,
            edge_color="red",
        )

    plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ---------- RUTE 1 ----------
    graph1 = build_graph(stances_route1, edges_route1)
    path1, cost_sq1, exp1 = dijkstra(graph1, "S1", "S10")
    lam_route1 = node_cost(stances_route1["S1"]) + cost_sq1

    print("Rute 1 – Dijkstra")
    print("Bedste sti:", path1)
    print("λ_route:", lam_route1)
    print("Udvidede noder:", exp1)

    plot_graph(stances_route1, edges_route1,
               title="Dijkstra – stance-graf for rute 1",
               highlight_path=path1)

    # ---------- RUTE 2 ----------
    graph2 = build_graph(stances_route2, edges_route2)
    path2, cost_sq2, exp2 = dijkstra(graph2, "T1", "T9")
    lam_route2 = node_cost(stances_route2["T1"]) + cost_sq2

    print("\nRute 2 – Dijkstra")
    print("Bedste sti:", path2)
    print("λ_route:", lam_route2)
    print("Udvidede noder:", exp2)

    plot_graph(stances_route2, edges_route2,
               title="Dijkstra – stance-graf for rute 2",
               highlight_path=path2)
