"""Regression of outcomes with 3 or more categories, ordered or not, with 18 digits and by other steps than bstats. Used by update_test_answers.py and verify."""
import math
import numpy as np
from scipy import stats
from scipy.optimize import linprog
from likelihood import L, climb, end, parts, solve


class Ordered:
    """The category of each row by how likely it is to be above each step. A design has a row for each of those."""
    def __init__(self, y, many): self.y, self.many = np.array(y), many

    def begin(self): return np.tile([np.log(L((self.y > k).sum()) / (self.y <= k).sum()) for k in range(self.many - 1)], len(self.y)).astype(L)

    def look(self, X, beta):
        n, m = len(self.y), self.many - 1
        with np.errstate(all="ignore"):
            t = (X @ beta).reshape(n, m)
            above, not_above = (np.pad(v, ((0, 0), (1, 1)), constant_values=c) for v, c in ((1 / (1 + np.exp(-t)), 0), (1 / (1 + np.exp(t)), 0)))
            above[:, 0], not_above[:, -1] = 1, 1
            i, k = np.arange(n), self.y
            # The difference of two chances on the side where both are small.
            own = np.where(above[i, k] < 0.5, above[i, k] - above[i, k + 1], not_above[i, k + 1] - not_above[i, k])
            if not (own > 0).all() or not np.isfinite(own).all(): return -L("inf"), np.zeros(X.shape[1], L), np.eye(X.shape[1], dtype=L)
            f = above * not_above
            f[:, 0] = f[:, -1] = 0
            tilt = f * (not_above - above)
            Z = np.concatenate([np.zeros((n, 1, X.shape[1]), L), X.reshape(n, m, -1), np.zeros((n, 1, X.shape[1]), L)], 1)
            low, high = Z[i, k], Z[i, k + 1]
            g = (f[i, k][:, None] * low - f[i, k + 1][:, None] * high) / own[:, None]
            bends = g.T @ g - (low * (tilt[i, k] / own)[:, None]).T @ low + (high * (tilt[i, k + 1] / own)[:, None]).T @ high
        return np.log(own).sum(), g.sum(0), bends


class Unordered:
    """The category of each row by its odds rather than the first. A design has a row for each of the others."""
    def __init__(self, y, many): self.y, self.many = np.array(y), many

    def begin(self): return np.tile([np.log(L((self.y == k).sum()) / (self.y == 0).sum()) for k in range(1, self.many)], len(self.y)).astype(L)

    def look(self, X, beta):
        n, m = len(self.y), self.many - 1
        t = np.column_stack([np.zeros(n, L), (X @ beta).reshape(n, m)])
        t = t - t.max(1, keepdims=True)
        p = np.exp(t) / np.exp(t).sum(1, keepdims=True)
        Z = np.concatenate([np.zeros((n, 1, X.shape[1]), L), X.reshape(n, m, -1)], 1)
        middle = np.einsum("nk,nkp->np", p, Z)
        off = Z - middle[:, None]
        return (t[np.arange(n), self.y] - np.log(np.exp(t).sum(1))).sum(), off[np.arange(n), self.y].sum(0), np.einsum("nk,nkp,nkq->pq", p, off, off)


def designs(Z, m, ordered):
    """A column for the start of each log, and then for each predictor one, or one for each log."""
    n, one = len(Z), np.eye(m, dtype=L)
    starts = np.tile(one, (n, 1))
    return starts, [np.repeat(z, m)[:, None] if ordered else np.kron(z[:, None], one) for z in Z.T]


def separated(columns, y, ordered):
    """Whether some direction never makes an outcome less likely, and some more. That is a question for linear programming."""
    X, y, m = np.array(columns, float).T, np.array(y), max(y)
    starts, each = designs((X - X.mean(0)) / X.std(0), m, ordered)
    D = np.hstack([starts, *each]).astype(float).reshape(len(y), m, -1)
    rows = []
    for d, k in zip(D, y):
        if ordered: rows += ([d[k - 1]] if k > 0 else []) + ([-d[k]] if k < m else [])
        else: rows += [(d[k - 1] if k else 0) - (d[j - 1] if j else 0) for j in range(m + 1) if j != k]
    A = np.array(rows)
    return linprog(-A.sum(0), A_ub=np.vstack([-A, A]), b_ub=np.r_[np.zeros(len(A)), np.ones(len(A))], bounds=(None, None)).fun < -1e-6


def categories(columns, y, ordered, level, tail, q, some, weights=None, pair=(2, 1)):
    """`pair` are the two categories that `weights` compare when they have no order."""
    X = np.array(columns, L).T
    n, p = X.shape
    m = max(y)
    middle, spread = X.mean(0), X.std(0)
    Z, y = (X - middle) / spread, (Ordered if ordered else Unordered)(y, m + 1)
    starts, each = designs(Z, m, ordered)
    D = np.hstack([starts, *each])
    beta, best = climb(D, y)
    wide = 1 if ordered else m
    slopes = beta[m:].reshape(p, wide) / spread[:, None]
    sizes = [(y.y == k).sum() for k in range(m + 1)]
    null = sum(L(s) * np.log(L(s) / n) for s in sizes)
    out = {"log": best, "r2": 1 - best / null, **{f"start{k}": beta[k] - slopes[:, k if wide > 1 else 0] @ middle for k in range(m)}}

    def against(l, steps, name):
        x = float(2 * (best - l))
        out.update({f"{name}.stat": x, f"{name}.p": stats.chi2.sf(x, steps), f"{name}.effect": 1 - best / l})
    against(null, p * wide, "all")
    if some: against(climb(np.hstack([starts, *[e for j, e in enumerate(each) if j not in some]]), y)[1] if len(some) < p else null, len(some) * wide, "some")
    left = {"two_sided": (1 - level) / 2, "less": 0, "greater": 1 - level}[tail]
    right = {"two_sided": (1 - level) / 2, "less": 1 - level, "greater": 0}[tail]

    def ratio(want, name):
        """About a weighted sum of the coefficients, which takes the place of the one with the largest weight."""
        w = np.concatenate([np.zeros(m, L), (np.array(want, L).reshape(p, wide) / spread[:, None]).ravel()])
        j = int(np.argmax(abs(w)))
        E = np.column_stack([D[:, j] / w[j], *[D[:, i] - D[:, j] * w[i] / w[j] for i in range(len(w)) if i != j]])
        b, _ = climb(E, y)
        size = 1 / np.sqrt((E[:, 0] ** 2).mean())
        E[:, 0] *= size
        b[0] /= size
        bends = parts(E, y, b)[2]
        z = float(np.sign(b[0]) * np.sqrt(2 * max(best - climb(E[:, 1:], y)[1], 0)))
        out.update({f"{name}.log": b[0] * size, f"{name}.value": np.exp(b[0] * size), f"{name}.stat": z, f"{name}.p": {"two_sided": 2 * stats.norm.sf(abs(z)), "less": stats.norm.cdf(z), "greater": stats.norm.sf(z)}[tail]})
        out[f"{name}.low"] = np.exp(end(E, y, b, best, bends, -stats.norm.isf(left)) * size) if left else 0.0
        out[f"{name}.high"] = np.exp(end(E, y, b, best, bends, stats.norm.isf(right)) * size) if right else math.inf

    unit = lambda i: [float(v == i) for v in range(p * wide)]
    for j in range(p):
        for k in range(wide): ratio(unit(j * wide + k), f"x{j}" if ordered else f"x{j}.{k + 1}")
    if weights:
        w = np.zeros((p, wide))
        if ordered: w[:, 0] = weights
        else:
            for k, sign in zip(pair, (1, -1)):
                if k: w[:, k - 1] = sign * np.array(weights)
        ratio(w.ravel(), "sum")

    # Chances, with errors that follow from how the likelihood bends.
    here = (np.array(q, L) - middle) / spread
    s, e = designs(here[None], m, ordered)
    A = np.hstack([s, *e])
    t, bends = A @ beta, parts(D, y, beta)[2]
    if ordered:
        above = np.r_[L(1), 1 / (1 + np.exp(-t)), L(0)]
        chances = above[:-1] - above[1:]
        f = (above * (1 - above))[:, None] * np.vstack([0 * A[:1], A, 0 * A[:1]])
        ways = f[:-1] - f[1:]
    else:
        up = np.exp(np.r_[L(0), t] - max(L(0), t.max()))
        chances = up / up.sum()
        Z = np.vstack([0 * A[:1], A])
        ways = chances[:, None] * (Z - chances @ Z)
    for k in range(m + 1):
        c = chances[k]
        g = ways[k] / (c * (1 - c))
        odds, off = np.log(c / (1 - c)), stats.norm.isf((1 - level) / 2) * np.sqrt(g @ solve(bends, g))
        out.update({f"at{k}.{name}": 1 / (1 + np.exp(-v)) for name, v in (("value", odds), ("low", odds - off), ("high", odds + off))})
    if ordered:
        logs = np.round((D @ beta).reshape(n, m)[:, 0] / max(1, float(abs(D @ beta).max())), 14)
        right_, pairs = 0.0, 0
        for a in range(m + 1):
            for b in range(a):
                gaps = logs[y.y == a][:, None] - logs[y.y == b][None]
                right_, pairs = right_ + (gaps > 0).sum() + 0.5 * (gaps == 0).sum(), pairs + gaps.size
        out["concordance"] = right_ / pairs
        # The slopes of the likelihood with a ratio of its own at each step, and how much they would vary over the outcomes that the model expects.
        T = (D @ beta).reshape(n, m)
        up, down = 1 / (1 + np.exp(-T)), 1 / (1 + np.exp(T))
        for name, at in [*((f"steady{j}", [j]) for j in range(p)), ("steadyall", list(range(p)))]:
            E = np.hstack([D, *[np.kron(Z[:, [j]], np.eye(m, dtype=L)[:, 1:]) for j in at]]).reshape(n, m, -1)
            F = np.concatenate([0 * E[:, :1], (up * down)[:, :, None] * E, 0 * E[:, :1]], 1)
            score = F[:, :-1] - F[:, 1:]
            chance = np.column_stack([down[:, 0], *[up[:, k - 1] * down[:, k] * -np.expm1(T[:, k] - T[:, k - 1]) for k in range(1, m)], up[:, -1]])
            u = (score[np.arange(n), y.y] / chance[np.arange(n), y.y][:, None]).sum(0)
            info = np.einsum("nkp,nk,nkq->pq", score, 1 / chance, score)
            x, df = float(u @ solve(info, u)), len(at) * (m - 1)
            out.update({f"{name}.stat": x, f"{name}.p": stats.chi2.sf(x, df)})
    return {k: float(v) for k, v in out.items()}
