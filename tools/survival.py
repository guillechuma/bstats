"""Waits with open ones and Cox regression with 18 digits or more, by other steps than bstats: plain sums over everyone still
waiting, and ends of intervals from likelihood.py. Used by update_test_answers.py and verify."""
import math
from fractions import Fraction as F
import mpmath as m, numpy as np
from scipy import stats
from likelihood import L, climb, end, held, solve

m.mp.dps = 40
real = lambda f: m.mpf(f.numerator) / f.denominator


def steps(waits, happened):
    out, left = [], F(1)
    for t in sorted({t for t, e in zip(waits, happened) if e}):
        n, d = sum(w >= t for w in waits), sum(w == t and e for w, e in zip(waits, happened))
        left *= F(n - d, n)
        out.append((t, n, d, left))
    return out


def one_beta(parts):
    """The beta distribution with the mean and variance of a product of independent ones."""
    mean = square = F(1)
    for a, b in parts: mean, square = mean * F(a, a + b), square * F(a * (a + 1), (a + b) * (a + b + 1))
    size = (mean - square) / (square - mean**2)
    return real(mean * size), real((1 - mean) * size)


def sides(waits, happened, time):
    """The share of the probability below x, halfway between the two beta products (Fay and Brittain's mid-p)."""
    parts = [(n - d + 1, d) for t, n, d, _ in steps(waits, happened) if t <= time]
    after = sum(w > time for w in waits)
    most = one_beta(parts) if parts else None
    fewest = one_beta(parts + [(after, 1)]) if after else None
    part = lambda ab, x: m.betainc(*ab, 0, x, regularized=True)
    return lambda x: ((part(fewest, x) if fewest else 1) + (part(most, x) if most else 0)) / 2


def waiting(waits, happened, time, level):
    left = [s[3] for s in steps(waits, happened) if s[0] <= time]
    below, out, ends = sides(waits, happened, time), (1 - m.mpf(level)) / 2, []
    for goal in (out, 1 - out):
        a, b = m.mpf(0), m.mpf(1)
        if below(a) >= goal: ends.append(a); continue
        if below(1 - m.mpf(10)**-30) < goal: ends.append(b); continue
        for _ in range(70):
            c = (a + b) / 2
            a, b = (c, b) if below(c) < goal else (a, c)
        ends.append(b)
    return left[-1] if left else F(1), *ends


def first(times, true):
    """The first time where something is true, one by one when there are few, and otherwise by halving."""
    if len(times) <= 40: return next((t for t in times if true(t)), math.inf)
    a, b = 0, len(times)
    while a < b:
        c = (a + b) // 2
        a, b = (a, c) if true(times[c]) else (c + 1, b)
    return times[a] if a < len(times) else math.inf


def quantile(waits, happened, p, level):
    s, left, out = steps(waits, happened), 1 - F(p).limit_denominator(1000), (1 - m.mpf(level)) / 2 * (1 - m.mpf(10)**-12)
    at = [i for i, x in enumerate(s) if x[3] <= left]
    value = None if not at else (s[at[0]][0] + s[at[0] + 1][0]) / 2 if s[at[0]][3] == left and at[0] + 1 < len(s) else s[at[0]][0]
    low = first(sorted(set(waits)), lambda t: sides(waits, happened, t)(real(left)) >= out)
    high = first([x[0] for x in s], lambda t: 1 - sides(waits, happened, t)(real(left)) < out)
    return value, low, high


def average(waits, happened, until, level):
    s = [x for x in steps(waits, happened) if x[0] <= until]
    edges, height = [F(0)] + [F(x[0]) for x in s] + [F(until)], [F(1)] + [x[3] for x in s]
    areas = [h * (b - a) for h, a, b in zip(height, edges, edges[1:])]
    error = m.sqrt(real(sum((sum(areas[i + 1:])**2 * F(d, n * (n - d)) for i, (_, n, d, _) in enumerate(s) if n > d), F(0))))
    z = m.sqrt(2) * m.erfinv(m.mpf(level))
    return real(sum(areas)), error, real(sum(areas)) - z * error, real(sum(areas)) + z * error


def log_rank(*strata):
    """Expected events, the statistic, its degrees of freedom and the p-value, from fractions. Each stratum has every group."""
    k = len(strata[0])
    E, V, happened = [F(0)] * k, [[F(0)] * k for _ in range(k)], [e for groups in strata for g in groups for e in g[1]]
    for groups in strata:
        waits, who = [w for g in groups for w in g[0]], [i for i, g in enumerate(groups) for _ in g[0]]
        for t, n, d, _ in steps(waits, [e for g in groups for e in g[1]]):
            at = [sum(w >= t for w, i in zip(waits, who) if i == g) for g in range(k)]
            for g in range(k):
                E[g] += F(d * at[g], n)
                for h in range(k):
                    if n > 1: V[g][h] += F(d * (n - d), n - 1) * (F(at[g], n) * (g == h) - F(at[g] * at[h], n * n))
    # As many degrees of freedom as differences that the data says something about: the rank of V. A group that was never next to
    # another one adds nothing, and neither does the last of those that were.
    A, rank = [[V[g][h] for h in range(k)] + [sum(sum(groups[g][1]) for groups in strata) - E[g]] for g in range(k)], []
    U = [row[-1] for row in A]
    for i in range(k):
        # What is left of V has no negative directions, so a 0 here means that the whole row is.
        if not A[i][i]: continue
        rank.append(i)
        A[i] = [x / A[i][i] for x in A[i]]
        for j in range(k):
            if j != i: A[j] = [x - A[j][i] * y for x, y in zip(A[j], A[i])]
    if not rank: return E, None
    chi = sum(U[i] * A[i][-1] for i in rank)
    return E, (float(real(chi)), len(rank), float(m.gammainc(m.mpf(len(rank)) / 2, real(chi) / 2, regularized=True)), float(1 - m.exp(-real(chi) / sum(happened))))


class Order:
    """Rows from short to long waits, for `parts` in likelihood.py. Only rows with the same number in `within` are compared."""
    def __init__(self, waits, happened, within=None):
        w, e, s = np.array(waits, float), np.array(happened, bool), np.array(within if within is not None else [0] * len(waits))
        self.at = [(g, t) for g in sorted(set(s)) for t in sorted(set(w[e & (s == g)]))]
        self.sets = [(np.where((w >= t) & (s == g))[0], np.where((w == t) & e & (s == g))[0]) for g, t in self.at]
        self.late = [1 - math.prod(F(n - d, n) for at, n, d, _ in steps(waits, happened) if at < t) for _, t in self.at]
        self.events = int(e.sum())

    def look(self, X, beta, weights=None):
        """The log of the partial likelihood, its slopes and minus its bends, with a weight for each time."""
        k = X.shape[1]
        logs = X @ beta
        l, up, bends, self.steps = L(0), np.zeros(k, L), np.zeros((k, k), L), []
        for j, (still, tied) in enumerate(self.sets):
            c = L(1) if weights is None else L(weights[j])
            top = logs[still].max()
            e, x = np.exp(logs[still] - top), X[still]
            f, y = np.exp(logs[tied] - top), X[tied]
            for g in range(len(tied)):
                w = np.concatenate([e, -f * L(g) / len(tied)])
                z = np.vstack([x, y])
                s = w.sum(); mean = w @ z / s
                l += logs[tied[g]] - top - np.log(s)
                up += c * (X[tied[g]] - mean)
                bends += c * ((z - mean) * w[:, None]).T @ (z - mean) / s
                self.steps.append((self.at[j], top, s, mean))
        return l, up, bends


def cox(columns, waits, happened, level, tail, q, some, weights=None, time=None, within=None):
    """`time` is for the group 0 of `within`."""
    X = np.array(columns, L).T
    order = Order(waits, happened, within)
    k = X.shape[1]
    part = sorted({int(i) for still, _ in order.sets for i in still})
    X = X[part]
    keep = {i: j for j, i in enumerate(part)}
    order.sets = [(np.array([keep[int(i)] for i in a]), np.array([keep[int(i)] for i in b])) for a, b in order.sets]
    middle, spread = X.mean(0), X.std(0)
    Z = (X - middle) / spread
    beta, best = climb(Z, order)
    alone, out = order.look(Z, np.zeros(k, L))[0], {"log": best}
    share = lambda x: 1 - math.exp(-x / order.events)
    out["r2"] = share(float(2 * (best - alone)))
    logs, above, pairs = (Z @ beta).astype(float), 0, 0
    for still, tied in order.sets:
        others = np.setdiff1d(still, tied)
        for i in tied: above += (logs[others] < logs[i] - 1e-12).sum() + (abs(logs[others] - logs[i]) <= 1e-12).sum() / 2; pairs += len(others)
    out["concordance"] = above / pairs if pairs else 0.5

    def against(l, df, name):
        x = float(2 * (best - l))
        out.update({f"{name}.stat": x, f"{name}.p": stats.chi2.sf(x, df), f"{name}.effect": share(x)})

    against(alone, k, "all")
    if some: against(climb(np.delete(Z, some, 1), order)[1] if len(some) < k else alone, len(some), "some")
    left = {"two_sided": (1 - level) / 2, "less": 0, "greater": 1 - level}[tail]
    right = {"two_sided": (1 - level) / 2, "less": 1 - level, "greater": 0}[tail]

    def ratio(D, unit, name):
        b, _ = climb(D, order)
        bends = order.look(D, b)[2]
        z = float(np.sign(b[0]) * np.sqrt(2 * max(best - (climb(D[:, 1:], order)[1] if D.shape[1] > 1 else alone), 0)))
        out.update({f"{name}.log": b[0] / unit, f"{name}.value": np.exp(b[0] / unit), f"{name}.stat": z})
        out[f"{name}.p"] = {"two_sided": 2 * stats.norm.sf(abs(z)), "less": stats.norm.cdf(z), "greater": stats.norm.sf(z)}[tail]
        out[f"{name}.low"] = np.exp(end(D, order, b, best, bends, -stats.norm.isf(left)) / unit) if left else 0.0
        out[f"{name}.high"] = np.exp(end(D, order, b, best, bends, stats.norm.isf(right)) / unit) if right else math.inf

    for j in range(k): ratio(Z[:, [j] + [i for i in range(k) if i != j]], spread[j], f"x{j}")
    if weights:
        w = np.array(weights, L) / spread
        j = int(np.argmax(abs(w)))
        ratio(np.column_stack([Z[:, j] / w[j], *[Z[:, i] - Z[:, j] * w[i] / w[j] for i in range(k) if i != j]]), 1, "sum")
    # The chance of still waiting, with its interval around the log of the cumulative hazard.
    bends = order.look(Z, beta)[2]
    if time is not None:
        x = (np.array(q, L) - middle) / spread
        log = x @ beta
        done = [(np.exp(log - top) / s, mean) for at, top, s, mean in order.steps if at[0] == 0 and at[1] <= time]
        hazard = sum(h for h, _ in done)
        far = sum(h * (x - mean) for h, mean in done)
        error = np.sqrt(sum(h * h for h, _ in done) + far @ solve(bends, far))
        wide = stats.norm.isf((1 - level) / 2) * error / hazard
        out.update({"at.value": np.exp(-hazard), "at.low": np.exp(-hazard * np.exp(wide)), "at.high": np.exp(-hazard * np.exp(-wide))})
    # Whether ratios change with the share that has had the event.
    late = [float(v) for v in order.late]
    up, mixed, squared = order.look(Z, beta, late)[1], order.look(Z, beta, late)[2], order.look(Z, beta, [v * v for v in late])[2]
    own = squared - mixed @ np.column_stack([solve(bends, mixed[:, j]) for j in range(k)])
    for name, at in [(f"steady{j}", [j]) for j in range(k)] + [("steadyall", list(range(k)))]:
        # A predictor that only differs among those waiting at one time leaves nothing but rounding.
        if any(own[j, j] <= 1e-13 * bends[j, j] for j in at): continue
        if min(np.linalg.eigvalsh((own[np.ix_(at, at)] / np.sqrt(np.outer(np.diag(squared)[at], np.diag(squared)[at]) + 1e-300)).astype(float))) < 1e-9: continue
        chi = float(up[at] @ solve(own[np.ix_(at, at)], up[at]))
        out.update({f"{name}.stat": chi, f"{name}.p": stats.chi2.sf(chi, len(at))})
    return {a: float(b) for a, b in out.items()}
