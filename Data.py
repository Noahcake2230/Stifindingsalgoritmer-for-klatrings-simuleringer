# model.py
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List
import math

# ---------- Datatyper ----------

@dataclass(frozen=True)
class Stance:
    name: str
    lh: Optional[str]
    rh: Optional[str]
    lf: Optional[str]
    rf: Optional[str]

# ---------- Holds + typer ----------
holds: Dict[str, Dict] = {
    "C4":  {"pos": (3.0, 4.0),  "type": "pinch"},
    "C7":  {"pos": (3.0, 7.0),  "type": "sloper"},
    "C10":  {"pos": (3.0, 10.0),  "type": "sloper"},
    "E8":  {"pos": (5.0, 8.0),  "type": "crimp"},
    "F5":  {"pos": (6.0, 5.0),  "type": "pinch"},
    "F12":  {"pos": (6.0, 12.0),  "type": "crimp"},
    "G13":  {"pos": (7.0, 13.0),  "type": "pinch"},
    "H18":  {"pos": (8.0, 18.0),  "type": "jug"},
    "J9": {"pos": (10.0, 9.0), "type": "sloper"},
    "J16": {"pos": (10.0, 16.0), "type": "sloper"},
    "K13": {"pos": (11.0, 13.0), "type": "crimp"},
    "K15": {"pos": (11.0, 15.0), "type": "crimp"},

    # rute 2
    "B8": {"pos": (2.0, 8.0), "type": "pinch"},
    "D11": {"pos": (4.0, 11.0), "type": "pinch"},
    "D13": {"pos": (4.0, 13.0), "type": "crimp"},
    "F16": {"pos": (6.0, 16.0), "type": "jug"},
    "F18": {"pos": (6.0, 18.0), "type": "sloper"},
    "H13": {"pos": (8.0, 13.0), "type": "crimp"},
}

TAU = {  # type-costs fra Resul-tabel
    "jug":   0.3,
    "sloper": 0.5,
    "pocket": 0.5,
    "pinch":  0.6,
    "crimp":  1.0,
}

def hold_pos(hid: Optional[str]) -> Optional[Tuple[float,float]]:
    if hid is None:
        return None
    return holds[hid]["pos"]

def hold_tau(hid: Optional[str]) -> Optional[float]:
    if hid is None:
        return None
    return TAU[holds[hid]["type"].lower()]

# ---------- Stances for rute 1 ----------

stances_route1: Dict[str, Stance] = {
    "S1": Stance("S1", "C4",  "F5",  None,  None),
    "S2": Stance("S2", "C7",  "F5",  "C4", None),
    "S3": Stance("S3", "C7",  "E8",  "C4", None),
    "S4": Stance("S4", "C7",  "E8",  "C4", "F5"),
    "S5": Stance("S5", "C10", "E8",  "C7", "F5"),
    "S6": Stance("S6", "C10", "F12", "C7", "E8"),
    "S7": Stance("S7", "G13", "F12", "C10","E8"),
    "S8": Stance("S8", "G13", "K13", "F12","J9"),
    "S9": Stance("S9", "J16", "K15", "G13","K13"),
    "S10":Stance("S10","H18","H18","J16","K15"),
    # ekstra stances v2
    "S5v2":  Stance("S5v2",  "C10","E8",  None,  None),
    "S6v2":  Stance("S6v2",  "C10","F12", "C7",  "J9"),
    "S10v2": Stance("S10v2", "H18","H18", None,  None),
}

edges_route1: List[Tuple[str,str]] = [
    ("S1","S2"), ("S2","S3"), ("S3","S4"), ("S4","S5"),
    ("S5","S6"), ("S6","S7"), ("S7","S8"), ("S8","S9"), ("S9","S10"),
    ("S4","S5v2"), ("S5v2","S6v2"), ("S9","S10v2"),
]

# ---------- Stances for rute 2 (samme idé, bare med T1..T9 + v2) ----------
stances_route2: Dict[str, Stance] = {
    "T1": Stance("T1", "C4", "C4", None, None),
    "T2": Stance("T2", "B8", "C4", "C4", None),
    "T3": Stance("T3", "B8", "D11", None, "C4"),
    "T4": Stance("T4", "D11", "D11", "B8", "C4"),
    "T5": Stance("T5", "D13", "D11", "B8", "C4"),
    "T6": Stance("T6", "D13", "H13", "B8", None),
    "T7": Stance("T7", "D13", "F16", None, "H13"),
    "T8": Stance("T8", "F16", "F16", "D13", "H13"),
    "T9": Stance("T9", "F18", "F18", "D13", "H13"),

    # ekstra grene (v2) til rute 2
    "T2v2": Stance("T2v2", "C4", "D11", None, "C4"),
    "T5v2": Stance("T5v2", "D11", "D13", "B8", "C4"),
    "T6v2": Stance("T6v2", "D13", "D13", "B8", None),
}

edges_route2: List[Tuple[str,str]] = [
    ("T1", "T2"), ("T2", "T3"), ("T3", "T4"), ("T4", "T5"),
    ("T5", "T6"), ("T6", "T7"), ("T7", "T8"), ("T8", "T9"),
    # ekstra grene
    ("T1", "T2v2"),
    ("T4", "T5v2"),
    ("T5", "T6v2"),
]
params = {
    "c_free":      1.0,
    "c_unique":    1.5,
    "c_align":     2.0,
    "c_stretched": 2.0,
    "c_type":      1.0,
    "dh2h":        1.8,
    "df2f":        1.5,
    "dh2f":        2.3,
    "t_COM":       0.4,
    "t_min":       0.2,
    "t_max":       0.9,
    "dfree2hold":  1.0,
    "c_limbs":     1.0,
}
def lambda_free(st: Stance, c_free: float) -> float:
    limbs = [st.lh, st.rh, st.lf, st.rf]
    free = sum(1 for h in limbs if h is None)
    return max(0.0, (free - 1) * c_free)

def lambda_unique(st: Stance, c_unique: float) -> float:
    limbs = [st.lh, st.rh, st.lf, st.rf]
    attached = [h for h in limbs if h is not None]
    u = len(set(attached))
    if u >= 3:
        return 0.0
    elif u == 2:
        return c_unique
    elif u == 1:
        return 2 * c_unique
    else:
        return 0.0

def lambda_align(st: Stance, t_COM: float, c_align: float) -> float:
    positions = [hold_pos(h) for h in (st.lh, st.rh, st.lf, st.rf) if h is not None]
    if not positions:
        return 0.0
    h = len(positions)
    com_x = sum(p[0] for p in positions) / h
    com_z = sum(p[1] for p in positions) / h
    com = (com_x, com_z)
    max_dist = max(math.dist(com, p) for p in positions)
    return c_align if max_dist < t_COM else 0.0

def lambda_stretched(st: Stance, p: Dict[str, float]) -> float:
    dh2h, df2f, dh2f = p["dh2h"], p["df2f"], p["dh2f"]
    tmin, tmax = p["t_min"], p["t_max"]

    hh_min, hh_max = tmin*dh2h, tmax*dh2h
    ff_min, ff_max = tmin*df2f, tmax*df2f
    hf_min, hf_max = tmin*dh2f, tmax*dh2f

    def d(h1, h2):
        p1, p2 = hold_pos(h1), hold_pos(h2)
        if p1 is None or p2 is None:
            return None
        return math.dist(p1, p2)

    stretched = False

    # hånd–hånd
    dist = d(st.lh, st.rh)
    if dist is not None and not (hh_min <= dist <= hh_max):
        stretched = True

    # fod–fod
    dist = d(st.lf, st.rf)
    if dist is not None and not (ff_min <= dist <= ff_max):
        stretched = True

    # hånd–fod
    for hand in (st.lh, st.rh):
        for foot in (st.lf, st.rf):
            dist = d(hand, foot)
            if dist is not None and not (hf_min <= dist <= hf_max):
                stretched = True

    return p["c_stretched"] if stretched else 0.0

def lambda_type(st: Stance, c_type: float) -> float:
    ids = [st.lh, st.rh, st.lf, st.rf]
    attached = [i for i in ids if i is not None]
    if not attached:
        return 0.0
    total_tau = sum(hold_tau(hid) for hid in attached)
    return c_type * total_tau / len(attached)

def node_cost(st: Stance, p=params) -> float:
    return (
        lambda_free(st, p["c_free"])
        + lambda_unique(st, p["c_unique"])
        + lambda_align(st, p["t_COM"], p["c_align"])
        + lambda_stretched(st, p)
        + lambda_type(st, p["c_type"])
    )

def edge_cost(si: Stance, sj: Stance, p=params) -> float:
    dfree2hold = p["dfree2hold"]
    c_limbs = p["c_limbs"]

    old = [si.lh, si.rh, si.lf, si.rf]
    new = [sj.lh, sj.rh, sj.lf, sj.rf]

    ddist = 0.0
    moving = 0

    for h_old, h_new in zip(old, new):
        if h_old == h_new:
            continue
        moving += 1
        if h_old is None or h_new is None:
            ddist += dfree2hold
        else:
            ddist += math.dist(hold_pos(h_old), hold_pos(h_new))

    lambda_dist = ddist
    lambda_limbs = max(0.0, (moving - 1) * c_limbs)

    return lambda_dist + lambda_limbs

def transition_cost(si: Stance, sj: Stance, p=params) -> float:
    # λ(σ_i,σ_j) = λ_e(σ_i,σ_j) + λ_n(σ_j)
    return edge_cost(si, sj, p) + node_cost(sj, p)

def build_graph(stances: Dict[str, Stance],
                edges: List[Tuple[str,str]]) -> Dict[str, List[Tuple[str,float]]]:
    graph: Dict[str, List[Tuple[str,float]]] = {name: [] for name in stances}
    for u, v in edges:
        cost = transition_cost(stances[u], stances[v])
        graph[u].append((v, cost))
        # sørg for at v også ligger som node
        graph.setdefault(v, [])
    return graph

def average_height(st: Stance) -> float:
    """Gennemsnitlig højde (z-koordinat) for de greb, stancen bruger."""
    positions = [hold_pos(h) for h in (st.lh, st.rh, st.lf, st.rf) if h is not None]
    if not positions:
        return 0.0
    return sum(p[1] for p in positions) / len(positions)


def make_height_heuristic(stances: Dict[str, Stance],
                          goal_id: str,
                          scale: float = 0.1):
    """
    Returnerer en heuristikfunktion h(node_id) til A*.

    h(node) = (lodret afstand ned til mål) * scale
    scale holdes lille, så heuristikken ikke overestimerer alt for meget.
    """
    goal_z = average_height(stances[goal_id])

    def h(node_id: str) -> float:
        z = average_height(stances[node_id])
        dz = max(0.0, goal_z - z)  # hvis vi er over målet, så 0
        return scale * dz

    return h
