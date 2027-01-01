"""Average differences in chances with 18 digits, by another way than bstats: a general search under a constraint from places all over
what fits (SLSQP), and the last steps with differences of slopes for bends. Used by update_test_answers.py and verify."""
import math
import numpy as np
from scipy import optimize, stats
from categories import Ordered, Unordered, designs
from likelihood import L, Trials, climb, parts, solve


def shares(t, ordered):
    """The chances of all categories from the logs of each row, and how they change with each log. A single log is that of yes, which is the second category."""
    n, m = t.shape
    if ordered is None or ordered:
        f = 1 / (1 + np.exp(-t)) / (1 + np.exp(t))
        above = np.hstack([np.ones((n, 1), L), 1 / (1 + np.exp(-t)), np.zeros((n, 1), L)])
        below = np.hstack([np.zeros((n, 1), L), 1 / (1 + np.exp(t)), np.ones((n, 1), L)])
        own = np.where(above[:, :-1] < .5, above[:, :-1] - above[:, 1:], below[:, 1:] - below[:, :-1])
        turn = np.zeros((n, m + 1, m), L)
        for k in range(m): turn[:, k + 1, k] += f[:, k]; turn[:, k, k] -= f[:, k]
        return own, turn
    up = np.hstack([np.zeros((n, 1), L), t]); up = np.exp(up - up.max(1, keepdims=True)); own = up / up.sum(1, keepdims=True)
    return own, own[:, :, None] * (np.eye(m + 1, dtype=L)[None, :, 1:] - own[:, None, 1:])


def differences(columns, y, these, those, level, ordered=None, starts=None):
    """`ordered` is None for yes or no, given as 0 and 1, and for `Trials`. `starts` is how many places to look from.
    An end with ".rough" in its name has only ordinary digits, because the average is all but flat there."""
    X = np.array(columns, L).T; middle, spread = X.mean(0), X.std(0); n, p = X.shape; Z = (X - middle) / spread
    if ordered is None: m, y = 1, y if isinstance(y, Trials) else np.array(y, L)
    else: m = max(y); y = (Ordered if ordered else Unordered)(y, m + 1)
    # An average can go up and down again, and have several tops.
    starts = starts or (16 if m > 1 else 12)
    build = lambda Q: (lambda s, e: np.hstack([s, *e]))(*designs(Q, m, ordered is not False)); D = build(Z)
    A, B = (build((np.array(q, L).T - middle) / spread) for q in (these, those)); rows = len(A) // m
    beta, best = climb(D, y); bends = parts(D, y, beta)[2]; wide, far = 1.0, stats.norm.isf((1 - level) / 2)
    if isinstance(y, Trials) and y.measured:
        hit, miss = 1 / (1 + np.exp(-(D @ beta))), 1 / (1 + np.exp(D @ beta)); wide = float(np.sqrt(((y.hits * miss - y.misses * hit) ** 2 / (y.all * hit * miss)).sum() / (n - p - 1))); far = stats.t(n - p - 1).isf((1 - level) / 2)
    edge = far * wide; out = {}

    def average(b, k):
        (o, t), (u, v) = shares((A @ b).reshape(rows, m), ordered), shares((B @ b).reshape(rows, m), ordered)
        up = (np.einsum("nl,nlp->p", t[:, k], A.reshape(rows, m, -1)) - np.einsum("nl,nlp->p", v[:, k], B.reshape(rows, m, -1))) / rows
        return (o[:, k] - u[:, k]).mean(), up, o[:, k].mean(), u[:, k].mean()

    def bent(b, k):
        h = L(1e-6); return np.array([(average(b + h * e, k)[1] - average(b - h * e, k)[1]) / (2 * h) for e in np.eye(len(b), dtype=L)])

    C = np.linalg.inv(np.linalg.cholesky(bends.astype(float))).T; at = lambda v: beta + (C @ v).astype(L)
    room = dict(type="ineq", fun=lambda v: float(parts(D, y, at(v))[0] - best) + edge * edge / 2, jac=lambda v: C.T @ parts(D, y, at(v))[1].astype(float))

    def outward(way):
        """The last place in this direction that fits, which can be much further than the bends at the best model say."""
        low, high = 0.0, edge
        with np.errstate(all="ignore"):
            while room["fun"](high * way) > 0 and high < 1e6 * edge: low, high = high, 2 * high
            for _ in range(12):
                half = (low + high) / 2
                if room["fun"](half * way) > 0: low = half
                else: high = half
        return low * way

    def furthest(sign, k, begin):
        """The furthest average that fits, with ordinary digits from each of these places, and then with all of them: how far, where, and whether the last steps worked."""
        tops = []; begin = list(begin); middle = float(average(beta, k)[0])
        # In units of how far it gets from the best model, because the search stops at a distance of its own.
        far = max([sign * (float(average(at(v), k)[0]) - middle) for v in begin] + [0.0]); unit = min(1, far) or 1
        for v in begin:
            with np.errstate(all="ignore"):
                o = optimize.minimize(lambda v: -sign * (float(average(at(v), k)[0]) - middle) / unit, v, jac=lambda v: -sign * (C.T @ average(at(v), k)[1].astype(float)) / unit, constraints=[room], method="SLSQP", options=dict(ftol=1e-12, maxiter=200))
                if not np.isfinite(o.x).all() or room["fun"](o.x) < -1e-3: continue
                there = polished(at(o.x), k)
            if there: tops.append((*there, True))
            elif room["fun"](o.x) > -1e-9: tops.append((average(at(o.x), k)[0], at(o.x), False))
        return max(tops, key=lambda v: sign * v[0]) if tops else None

    def places(sign, k):
        r = np.random.default_rng(k); way = sign * (C.T @ average(beta, k)[1].astype(float)); yield way / np.linalg.norm(way) * edge
        # By turns as the data lets the coefficients go, as the coefficients themselves do, and to around where they are 0. These differ when columns are
        # almost the same. Some start at the edge itself, because an end there can have next to nothing around it that leads to it.
        for i in range(starts - 1):
            v = r.normal(size=len(beta))
            if i % 3 == 1: v = np.linalg.solve(C, v)
            if i % 3 == 2: home = np.linalg.solve(C, -beta.astype(float)); v = home / np.linalg.norm(home) + (0 if i == 2 else .3) * v / np.linalg.norm(v)
            yield outward(v / np.linalg.norm(v)) * (1 if i % 2 == 0 else r.uniform(.3, 1))

    def polished(b, k):
        there = refined(b, k)
        # Where every chance is 0 or 1 nothing bends, and then all steps are short, also far from the edge.
        return there if there and abs(2 * float(best - parts(D, y, there[1])[0]) / edge**2 - 1) < 1e-6 else None

    def refined(b, k):
        """Where the likelihood and the average pull in opposite directions, at the edge."""
        l, up, H = parts(D, y, b); g, turn, *_ = average(b, k); force = -(up @ turn) / (turn @ turn)
        for _ in range(60):
            l, up, H = parts(D, y, b); g, turn, *_ = average(b, k)
            if not np.isfinite(l): return None
            M = np.zeros((len(b) + 1,) * 2, L); q = bent(b, k); M[:-1, :-1] = H - force * (q + q.T) / 2; M[:-1, -1] = -turn; M[-1, :-1] = -up
            big = abs(M).max(1, keepdims=True); step = solve(M / big, np.append(up + force * turn, L(edge) ** 2 / 2 - (best - l)) / big[:, 0])
            long = float(np.sqrt(step[:-1] @ H @ step[:-1])); part = min(1, edge / long) if long > 0 else 1; b = b + part * step[:-1]; force += part * step[-1]
            if long < 1e-14 * edge: return average(b, k)[0], b
        return (average(b, k)[0], b) if long < 1e-11 * edge else None

    kinds = [1] if m == 1 else range(m + 1); ends = {(k, sign): furthest(sign, k, places(sign, k)) for k in kinds for sign in (-1, 1)}
    # Where one category is as likely as it gets, another can be too.
    if m > 1:
        found = [np.linalg.solve(C, (e[1] - beta).astype(float)) for e in ends.values() if e]
        for (k, sign), e in ends.items(): ends[k, sign] = max([v for v in (e, furthest(sign, k, found)) if v], key=lambda v: sign * v[0], default=None)
    for k in kinds:
        g, up, one, two = average(beta, k); name = "" if m == 1 else str(k)
        out[f"{name}.these"], out[f"{name}.those"], out[f"{name}.value"], out[f"{name}.error"] = one, two, g, wide * np.sqrt(up @ solve(bends, up))
        for side, sign in (("low", -1), ("high", 1)): e = ends[k, sign]; out[f"{name}.{side}" + ("" if e[2] else ".rough")] = e[0]
    return {k: float(v) for k, v in out.items()}


def spread_out(columns):
    """All rows with the highest value of the first predictor, and with the lowest."""
    x = columns[0]; return [[max(x)] * len(x), *columns[1:]], [[min(x)] * len(x), *columns[1:]]
