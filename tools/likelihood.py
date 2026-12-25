"""Logistic and Poisson regression with 18 digits, by other steps than bstats: normal equations on scaled columns, and each
end of an interval as one system of equations (Venzon and Moolgavkar). Used by update_test_answers.py and verify."""
import math
import numpy as np
from scipy import stats

L = np.longdouble


def solve(a, b):
    a, b = np.array(a, L), np.array(b, L)
    for i in range(len(a)):
        p = i + int(np.argmax(abs(a[i:, i])))
        a[[i, p]], b[[i, p]] = a[[p, i]], b[[p, i]]
        for j in range(i + 1, len(a)):
            f = a[j, i] / a[i, i]
            a[j] -= f * a[i]
            b[j] -= f * b[i]
    for i in range(len(a))[::-1]: b[i] = (b[i] - a[i, i + 1:] @ b[i + 1:]) / a[i, i]
    return b


class Counts:
    """Events, the log of the exposure of each, and whether their spread is measured."""
    def __init__(self, events, exposure, measured):
        self.events, self.logs, self.measured = np.array(events, L), np.log(np.array(exposure, L)), measured
        self.usual = np.array([math.lgamma(v + 1) for v in events], L)


def parts(X, y, beta):
    """The log of the likelihood, its slopes and minus its bends."""
    if hasattr(y, "look"): return y.look(X, beta)
    t = X @ beta
    if isinstance(y, Counts):
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.exp(t + y.logs)
            return (y.events * (t + y.logs) - mean - y.usual).sum(), X.T @ (y.events - mean), (X * mean[:, None]).T @ X
    s = np.where(y > 0, t, -t)
    p = 1 / (1 + np.exp(-t))
    return -np.logaddexp(L(0), -s).sum(), X.T @ (np.where(y > 0, 1 / (1 + np.exp(t)), -p)), (X * (p / (1 + np.exp(t)))[:, None]).T @ X


def climb(X, y):
    beta = np.zeros(X.shape[1], L)
    if isinstance(y, Counts): beta = solve(X.T @ X, X.T @ np.full(len(X), np.log(y.events.sum() / np.exp(y.logs).sum())))
    for _ in range(200):
        now, up, bends = parts(X, y, beta)
        step = solve(bends, up)
        while not parts(X, y, beta + step)[0] >= now and up @ step > 1e-20: step = step / 2
        beta = beta + step
        if up @ step < 1e-34: break
    return beta, parts(X, y, beta)[0]


def held(X, y, value):
    """The highest log of the likelihood when the first coefficient has this value (Levenberg and Marquardt)."""
    b, calm = np.concatenate([[L(value)], np.zeros(X.shape[1] - 1, L)]), L(1)
    now, up, bends = parts(X, y, b)
    for _ in range(3000):
        step = np.concatenate([[L(0)], solve(bends[1:, 1:] + calm * np.eye(len(b) - 1), up[1:])])
        l, u, h = parts(X, y, b + step)
        if l >= now:
            b, now, up, bends, calm = b + step, l, u, h, calm / 10
            if up[1:] @ step[1:] < 1e-34 and max(abs(up[1:])) < 1e-15: break
        else:
            calm *= 10
            if calm > 1e30: break
    return now


def halved_end(X, y, start, best, z):
    """The same as `end` by halving, which is slow but can't miss where the likelihood has a sharp corner."""
    goal, near, far = best - L(z) ** 2 / 2, L(start), L(start) + np.sign(z)
    while held(X, y, far) > goal: near, far = far, start + 2 * (far - start)
    for _ in range(70):
        middle = (near + far) / 2
        near, far = (middle, far) if held(X, y, middle) > goal else (near, middle)
    return (near + far) / 2


def end(X, y, beta, best, bends, z):
    """Where the first coefficient is as unlikely as z standard errors, with the others as likely as they can be."""
    inverse = solve(bends, np.eye(1, len(beta))[0])
    b = beta + z * inverse / np.sqrt(inverse[0])
    goal = best - L(z) ** 2 / 2
    size = lambda b: (lambda l, u, _: max(abs(l - goal), *(abs(u[1:]) if len(u) > 1 else [0])))(*parts(X, y, b))
    for _ in range(200):
        l, up, bends = parts(X, y, b)
        step = solve(np.vstack([up, -bends[1:]]), np.concatenate([[goal - l], -up[1:]]))
        part = L(1)
        while part > 1e-6 and (size(b + part * step) > size(b) or (b + part * step - beta)[0] * z <= 0): part /= 2
        b = b + part * step
        if max(abs(step)) < 1e-17 * (1 + max(abs(b))): break
    return b[0] if size(b) < 1e-11 and (b[0] - beta[0]) * z > 0 else halved_end(X, y, beta[0], best, z)


def logistic(columns, y, level, tail, q, some, weights=None):
    return model(columns, np.array(y), level, tail, q, some, weights)


def poisson(columns, events, exposure, measured, level, tail, q, some, weights=None):
    return model(columns, Counts(events, exposure, measured), level, tail, q, some, weights)


def model(columns, y, level, tail, q, some, weights):
    X = np.array(columns, L).T
    n, k = X.shape
    middle, spread = X.mean(0), X.std(0)
    Z = (X - middle) / spread
    ones = np.ones((n, 1), L)
    design = np.hstack([ones, Z])
    beta, best = climb(design, y)
    out = {"intercept": beta[0] - (beta[1:] * middle / spread).sum(), "log": best}
    # The most that any model could reach, which has every outcome as its own average.
    top, wide, df = L(0), 1.0, None
    if isinstance(y, Counts):
        e = y.events
        top = (np.where(e > 0, e * np.log(np.where(e > 0, e, 1)), 0) - e - y.usual).sum()
        rate = e.sum() / np.exp(y.logs).sum()
        null = (e * (np.log(rate) + y.logs) - rate * np.exp(y.logs) - y.usual).sum()
        mean = np.exp(design @ beta + y.logs)
        out["dispersion"] = ((e - mean) ** 2 / mean).sum() / (n - k - 1)
        if y.measured: wide, df = float(np.sqrt(out["dispersion"])), n - k - 1
    else:
        yes = int(y.sum())
        null = yes * math.log(yes / n) + (n - yes) * math.log(1 - yes / n)
        # Rows with the same odds count half. These have 19 digits, so what differs after 14 is rounding.
        odds = np.round((design @ beta) / max(1, float(np.abs(design @ beta).max())), 14)
        gaps = odds[y > 0][:, None] - odds[y == 0][None, :]
        out["concordance"] = float(np.where(gaps > 0, 1, np.where(gaps == 0, 0.5, 0)).mean())
    out["r2"] = 1 - (top - best) / (top - null)
    errors = stats.t(df) if df else stats.norm

    def against(l, steps, name):
        x = float(2 * (best - l)) / wide**2 / (steps if df else 1)
        out.update({f"{name}.stat": x, f"{name}.p": stats.f.sf(x, steps, df) if df else stats.chi2.sf(x, steps), f"{name}.effect": 1 - (top - best) / (top - l)})

    against(L(null), k, "all")
    if some: against(climb(np.delete(design, [i + 1 for i in some], 1), y)[1] if len(some) < k else L(null), len(some), "some")
    left = {"two_sided": (1 - level) / 2, "less": 0, "greater": 1 - level}[tail]
    right = {"two_sided": (1 - level) / 2, "less": 1 - level, "greater": 0}[tail]
    def ratio(D, unit, name):
        """About the first column of D, which is `unit` times as large as the one that is asked about."""
        b, _ = climb(D, y)
        bends = parts(D, y, b)[2]
        z = float(np.sign(b[0]) * np.sqrt(2 * max(best - climb(D[:, 1:], y)[1], 0))) / wide
        out.update({f"{name}.log": b[0] / unit, f"{name}.value": np.exp(b[0] / unit), f"{name}.stat": z})
        out[f"{name}.p"] = {"two_sided": 2 * errors.sf(abs(z)), "less": errors.cdf(z), "greater": errors.sf(z)}[tail]
        out[f"{name}.low"] = np.exp(end(D, y, b, best, bends, -wide * errors.isf(left)) / unit) if left else 0.0
        out[f"{name}.high"] = np.exp(end(D, y, b, best, bends, wide * errors.isf(right)) / unit) if right else math.inf

    for j in range(k): ratio(design[:, [j + 1] + [i for i in range(k + 1) if i != j + 1]], spread[j], f"x{j}")
    if weights:
        # The sum takes the place of the coefficient with the largest weight.
        w = np.array(weights, L) / spread
        j = int(np.argmax(abs(w)))
        others = [Z[:, i] - Z[:, j] * w[i] / w[j] for i in range(k) if i != j]
        ratio(np.column_stack([Z[:, j] / w[j], ones[:, 0], *others]), 1, "sum")
    # Around these values the intercept is the log of the odds there.
    D = np.hstack([ones, Z - (np.array(q, L) - middle) / spread])
    b, _ = climb(D, y)
    bends, z = parts(D, y, b)[2], wide * errors.isf((1 - level) / 2)
    for name, v in (("value", b[0]), ("low", end(D, y, b, best, bends, -z)), ("high", end(D, y, b, best, bends, z))): out[f"at.{name}"] = np.exp(v) if isinstance(y, Counts) else 1 / (1 + np.exp(-v))
    return {k: float(v) for k, v in out.items()}
