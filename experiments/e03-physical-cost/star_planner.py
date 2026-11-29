"""Minimum-cost uncapacitated star assignment via one s-t minimum cut.

Fixed required edges; each edge can be assigned to its left or right endpoint.
Opening a star costs setup[v], then each assigned edge has an orientation cost.
No cache interactions, per-star capacity limits, or rectangle actions are modeled.
"""
from __future__ import annotations

import collections
import math


class Flow:
    def __init__(self, count):
        self.g = [[] for _ in range(count)]

    def add(self, u, v, capacity):
        if not math.isfinite(capacity) or capacity < 0:
            raise ValueError("Capacities must be finite and nonnegative")
        a = [v, len(self.g[v]), float(capacity)]
        b = [u, len(self.g[u]), 0.]
        self.g[u].append(a)
        self.g[v].append(b)

    def cut(self, source, sink):
        total = 0.
        while True:
            level = [-1] * len(self.g)
            level[source] = 0
            queue = collections.deque([source])
            while queue:
                u = queue.popleft()
                for v, _, cap in self.g[u]:
                    if cap > 1e-10 and level[v] == -1:
                        level[v] = level[u] + 1
                        queue.append(v)
            if level[sink] == -1:
                break
            cursor = [0] * len(self.g)
            def push(u, amount):
                if u == sink:
                    return amount
                while cursor[u] < len(self.g[u]):
                    edge = self.g[u][cursor[u]]
                    v, reverse, cap = edge
                    if cap > 1e-10 and level[v] == level[u] + 1:
                        sent = push(v, min(amount, cap))
                        if sent > 1e-10:
                            edge[2] -= sent
                            self.g[v][reverse][2] += sent
                            return sent
                    cursor[u] += 1
                return 0.
            while True:
                sent = push(source, float("inf"))
                if sent <= 1e-10:
                    break
                total += sent
        reachable = {source}
        queue = collections.deque([source])
        while queue:
            u = queue.popleft()
            for v, _, cap in self.g[u]:
                if cap > 1e-10 and v not in reachable:
                    reachable.add(v)
                    queue.append(v)
        return total, reachable


def plan_stars(left_setup, right_setup, edges):
    """edges=[{left: key, right: key, left_cost: dL, right_cost: dR}].

    dL is the marginal branch cost when sharing the LEFT record. This need not
    equal dR. Node identities for the two sides remain distinct in self joins.
    """
    for value in [*left_setup.values(), *right_setup.values()]:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid setup cost")
    if len({(e["left"], e["right"]) for e in edges}) != len(edges):
        raise ValueError("Required edges must have distinct ordered identities")
    source, sink = 0, 1
    left_nodes = {key: i + 2 for i, key in enumerate(left_setup)}
    right_nodes = {key: i + 2 + len(left_nodes) for i, key in enumerate(right_setup)}
    flow = Flow(2 + len(left_nodes) + len(right_nodes))
    for k, v in left_setup.items():
        flow.add(left_nodes[k], sink, v)
    for k, v in right_setup.items():
        flow.add(source, right_nodes[k], v)
    # A finite upper bound is supplied by opening every left star.
    upper = sum(left_setup.values()) + sum(e["left_cost"] for e in edges)
    big = upper + sum(right_setup.values()) + sum(e["right_cost"] for e in edges) + 1
    constant = 0.
    for e in edges:
        u, v = left_nodes[e["left"]], right_nodes[e["right"]]
        dl, dr = e["left_cost"], e["right_cost"]
        if any(not math.isfinite(x) or x < 0 for x in [dl, dr]):
            raise ValueError("Invalid marginal cost")
        base = min(dl, dr)
        constant += base
        # Source side means selected-left but unselected-right.
        flow.add(source, u, dr - base)  # penalty if left is unavailable
        flow.add(v, sink, dl - base)    # penalty if right is unavailable
        flow.add(v, u, big)            # forbid neither endpoint being available
    cut, reachable = flow.cut(source, sink)
    left_selected = {k for k, v in left_nodes.items() if v in reachable}
    right_selected = {k for k, v in right_nodes.items() if v not in reachable}
    stars = collections.defaultdict(list)
    cost = sum(left_setup[k] for k in left_selected) + sum(right_setup[k] for k in right_selected)
    for i, e in enumerate(edges):
        options = []
        if e["left"] in left_selected:
            options.append((e["left_cost"], "left", e["left"]))
        if e["right"] in right_selected:
            options.append((e["right_cost"], "right", e["right"]))
        if not options:
            raise RuntimeError("Cut violated coverage")
        marginal, side, anchor = min(options, key=lambda x: (x[0], x[1]))
        stars[side, anchor].append(i)
        cost += marginal
    if not math.isclose(cost, cut + constant, rel_tol=1e-8, abs_tol=1e-7):
        raise RuntimeError("Cut and reconstructed assignment disagree")
    return {"cost": cost, "cut_cost": cut, "constant": constant,
            "selected_left": sorted(left_selected), "selected_right": sorted(right_selected),
            "stars": [{"side": side, "anchor": anchor, "edges": ids} for (side, anchor), ids in stars.items()]}
