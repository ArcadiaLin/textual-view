"""Inspectable exact algorithms for restricted, explicitly stated cost models."""
from functools import lru_cache
from itertools import permutations
from math import inf


def splits(s):
    """Oriented proper nonempty splits; orientation is intentional in counts."""
    a = (s - 1) & s
    while a:
        yield a, s ^ a
        a = (a - 1) & s


def transform(values, n, inverse=False):
    result = [x[:] for x in values]
    sign = -1 if inverse else 1
    for bit in range(n):
        step = 1 << bit
        for s in range(1 << n):
            if s & step:
                src, dst = result[s ^ step], result[s]
                for b, v in enumerate(src):
                    dst[b] += sign * v
    return result


def add_product(dst, a, b):
    """Integer polynomial product in Z[z]/(z**(B+1)); never Boolean subtraction."""
    for i, x in enumerate(a):
        if x:
            for j in range(len(dst) - i):
                if b[j]:
                    dst[i+j] += x*b[j]


def apply_modes(children, modes, gamma):
    result = [0] * len(children)
    for cost, risk in modes:
        if cost <= gamma:
            for b in range(risk, len(result)):
                result[b] += children[b-risk]
    return result


def feasible_counts(modes, n, budget, gamma, fast):
    """Count trees/modes by EXACT integer resource use, with local bottleneck <= gamma.

    Preconditions: identical logical output for all plans; local modes depend ONLY
    on S, not its split, child properties or caches. Singleton cost/resource = 0.
    """
    size = 1 << n
    table = [[0] * (budget+1) for _ in range(size)]
    zeta = {}
    for k in range(1, n+1):
        if k == 1:
            for s in range(size):
                if s.bit_count() == 1:
                    table[s][0] = 1
        else:
            if fast:
                products = [[0] * (budget+1) for _ in range(size)]
                for rank in range(1, k):
                    for s in range(size):
                        add_product(products[s], zeta[rank][s], zeta[k-rank][s])
                children = transform(products, n, inverse=True)
            for s in range(size):
                if s.bit_count() != k:
                    continue
                if not fast:
                    tmp = [0] * (budget+1)
                    for a, b in splits(s):
                        add_product(tmp, table[a], table[b])
                else:
                    tmp = children[s]
                    assert all(x >= 0 for x in tmp), 'Möbius result must be nonnegative at matching rank'
                table[s] = apply_modes(tmp, modes[s], gamma)
        if fast and k < n:
            layer = [table[s] if s.bit_count() == k else [0]*(budget+1) for s in range(size)]
            zeta[k] = transform(layer, n)
    return table


def budget_dp(modes, n, budget):
    """Independent min-max/knapsack DP; no ring transforms."""
    table = [[inf] * (budget+1) for _ in range(1 << n)]
    for s in range(1, 1 << n):
        if s.bit_count() == 1:
            table[s][0] = 0
            continue
        for a, b in splits(s):
            for cost, resource in modes[s]:
                for i, left in enumerate(table[a]):
                    for j in range(budget-resource-i+1):
                        r = resource+i+j
                        table[s][r] = min(table[s][r], max(cost, left, table[b][j]))
    return table


def optimize_convolution(modes, n, budget):
    if n == 1:
        return 0
    candidates = sorted({c for s in modes if s.bit_count() > 1 for c, _ in modes[s]})
    lo, hi = 0, len(candidates)
    while lo < hi:
        mid = (lo+hi)//2
        counts = feasible_counts(modes, n, budget, candidates[mid], fast=True)
        if any(counts[-1]):
            hi = mid
        else:
            lo = mid+1
    return candidates[lo] if lo < len(candidates) else inf


def reconstruct(modes, n, budget, gamma):
    counts = feasible_counts(modes, n, budget, gamma, fast=True)
    def visit(s, resource):
        if s.bit_count() == 1:
            assert resource == 0
            return s
        for a, b in splits(s):
            for index, (cost, r) in enumerate(modes[s]):
                if cost > gamma or r > resource:
                    continue
                for i in range(resource-r+1):
                    j = resource-r-i
                    if counts[a][i] and counts[b][j]:
                        return {'set': s, 'mode': index, 'left': visit(a,i), 'right': visit(b,j)}
        raise AssertionError('No witness for positive feasible count')
    resources = [b for b, x in enumerate(counts[-1]) if x]
    return visit((1 << n)-1, min(resources)) if resources else None


def predicate_order_dp(labels, costs):
    """Fixed labels, batch stages, no cross-predicate artifacts; unequal per-row cost."""
    m = len(costs)
    @lru_cache(None)
    def solve(s):
        if s == (1 << m)-1:
            return 0, ()
        survivors = [i for i, row in enumerate(labels) if all(row[p] for p in range(m) if s >> p & 1)]
        choices = []
        for p in range(m):
            if not s >> p & 1:
                suffix, order = solve(s | (1 << p))
                choices.append((sum(costs[p][i] for i in survivors)+suffix, (p,)+order))
        return min(choices)
    return solve(0)


def predicate_order_brute(labels, costs):
    choices = []
    for order in permutations(range(len(costs))):
        total = 0
        for i, row in enumerate(labels):
            for p in order:
                total += costs[p][i]
                if not row[p]:
                    break
        choices.append((total, order))
    return min(choices)
