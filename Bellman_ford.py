# run_bellman_ford.py

from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import networkx as nx

from Data import (
    stances_route1, stances_route2,
    edges_route1, edges_route2,
    build_graph, node_cost,
)

Graph = Dict[str, List[Tuple[str, float]]]


def bellman_ford(graph: Graph,
                 start: str,
                 goal: str) -> Tuple[List[str], float, int]:
    """
    Bellman–Ford på samme graf som Dijkstra og A*.

    Returnerer:
      - path: liste af node-id'er fra start til goal
      - cost_sq_sum: sum(lambda_step**2) langs stien
      - relaxations: hvor mange gange en kant faktisk forbedrede en distance
    """
    nodes: List[str] = list(graph.keys())

    # init afstande
    dist = {n: float("inf") for n in nodes}
    prev = {n: None for n in nodes}
    dist[start] = 0.0

    # lav simpel kant-liste (u, v, w)
    edges: List[Tuple[str, str, float]] = []
    for u, neighbours in graph.items():
        for v, lambda_step in neighbours:
            w = lambda_step ** 2         # samme som i Dijkstra/A*
            edges.append((u, v, w))

    relaxations = 0

    # |V|-1 iterationer
    for _ in range(len(nodes) - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != float("inf") and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                relaxations += 1
                updated = True
        if not updated:
            break  # vi er færdige tidligere

    # ingen vej fundet
    if dist[goal] == float("inf"):
        return [], float("inf"), relaxations

    # (her kunne man tjekke negative cycles, men alle vægte er ≥ 0 i din model)

    # rekonstruér sti
    path: List[str] = []
    cur: Optional[str] = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    return path, dist[goal], relaxations


def plot_graph(stances, edges, title: str, highlight_path=None):
    """Tegn stances-grafen og markér evt. Bellman–Ford-stien."""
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
            edge_color="blue",   # Bellman–Ford = blå
        )

    plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ---------- RUTE 1 ----------
    graph1 = build_graph(stances_route1, edges_route1)
    path1, cost_sq1, rel1 = bellman_ford(graph1, "S1", "S10")
    lambda_route1 = node_cost(stances_route1["S1"]) + cost_sq1

    print("Rute 1 – Bellman–Ford")
    print("Bedste sti:", path1)
    print("λ_route:", lambda_route1)
    print("Relaxationer:", rel1)

    plot_graph(stances_route1, edges_route1,
               title="Bellman–Ford – stance-graf for rute 1",
               highlight_path=path1)

    # ---------- RUTE 2 ----------
    graph2 = build_graph(stances_route2, edges_route2)
    path2, cost_sq2, rel2 = bellman_ford(graph2, "T1", "T9")
    lambda_route2 = node_cost(stances_route2["T1"]) + cost_sq2

    print("\nRute 2 – Bellman–Ford")
    print("Bedste sti:", path2)
    print("λ_route:", lambda_route2)
    print("Relaxationer:", rel2)

    plot_graph(stances_route2, edges_route2,
               title="Bellman–Ford – stance-graf for rute 2",
               highlight_path=path2)
