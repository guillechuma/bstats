"""Decides about one end of an interval of a Poisson regression, with 120 digits and nothing else than the definition. For data so
wild that the ends are where the 18 digits of ../likelihood.py run out, such as counts that vary 1e14 times as much as events do."""
from scipy import stats
from mpmath import mp, mpf, exp, log, sqrt, matrix, lu_solve, betainc, erfinv, findroot


def fit(X, y, off, start=None):
    """How surprising the counts are at best, with `off` added to every log. Newton's method on a convex function."""
    n, k = len(y), len(X)
    logs = lambda b: [off[i] + sum(b[j] * X[j][i] for j in range(k)) for i in range(n)]
    cost = lambda e: sum(exp(t) - v * t for t, v in zip(e, y))
    b = start or [mpf(0)] * k; e = logs(b); now = cost(e)
    for _ in range(4000):
        mean = [exp(t) for t in e]
        up = matrix([sum((y[i] - mean[i]) * X[j][i] for i in range(n)) for j in range(k)])
        bends = matrix(k, k)
        for p in range(k):
            for q in range(k): bends[p, q] = sum(mean[i] * X[p][i] * X[q][i] for i in range(n))
        most, digits = max(bends[p, p] for p in range(k)), 100
        while True:
            safe = bends.copy()
            for p in range(k): safe[p, p] += most * mpf(10)**-digits
            try: step = lu_solve(safe, up); break
            except ZeroDivisionError: digits -= 10
        gain, part = sum(up[p] * step[p] for p in range(k)), mpf(1)
        if gain < mpf(10)**-25: return b, now
        while part > mpf(2)**-200:
            there = [b[p] + part * step[p] for p in range(k)]; f = logs(there); then = cost(f)
            if then <= now - part * gain / 10: break
            part /= 2
        else: return b, now
        b, e, now = there, f, then
    raise ArithmeticError("no best fit")


def is_end(columns, counts, exposure, measured, weights, out, upper, end):
    """Whether `end` is the end of the interval for the ratio of a weighted sum. 0 and None are ends when even e^-750 or e^750 is inside."""
    before = mp.dps; mp.dps = 120
    try:
        y, X, n, k = [mpf(v) for v in counts], [[mpf(v) for v in x] for x in columns], len(counts), len(columns)
        # Around the means, which changes no ratio. Far from 0 a small step would change every rate by e^1000.
        X = [[v - sum(x) / n for v in x] for x in X]
        one, per = [mpf(1)] * n, [log(mpf(v)) for v in exposure] if exposure else [mpf(0)] * n
        b, best = fit([one] + X, y, per)
        spread, df = mpf(1), n - k - 1
        if measured:
            mean = [exp(per[i] + b[0] + sum(b[j + 1] * X[j][i] for j in range(k))) for i in range(n)]
            spread = sum((v - u)**2 / u for v, u in zip(y, mean)) / df
        out, open_ = mpf(out), end is None or end == 0
        need = findroot(lambda t: betainc(mpf(df) / 2, .5, 0, df / (df + t * t), regularized=True) / 2 - out, mpf(float(stats.t.isf(float(out), df)))) if measured else sqrt(2) * erfinv(1 - 2 * out)
        j = max(range(k), key=lambda i: abs(weights[i])); w = [mpf(v) for v in weights]; at = mpf(750 if upper else -750) if open_ else log(mpf(end))
        others = [[X[h][i] - X[j][i] * w[h] / w[j] for i in range(n)] for h in range(k) if h != j]
        # From the estimate to the end in steps, each from where the last two point to, because straight away the rates can be e^20000.
        middle, steps = sum(p * q for p, q in zip(w, b[1:])), 40
        now = last = [b[0]] + [b[h + 1] for h in range(k) if h != j]
        def root(value, start):
            there, cost = fit([one] + others, y, [per[i] + value / w[j] * X[j][i] for i in range(n)], start)
            return there, sqrt(2 * max(cost - best, 0) / spread)
        for t in range(1, steps + 1):
            there, far = root(middle + (at - middle) * t / steps, [2 * p - q for p, q in zip(now, last)])
            last, now = now, there
        if open_: return bool(far < need)
        # Nine digits of the end, which can be fewer or more of the root. The true one is between these two.
        near, beyond = (at + side * mpf(10)**-9 * (1 if upper else -1) for side in (-1, 1))
        return bool(root(near, now)[1] < need < root(beyond, now)[1])
    finally: mp.dps = before
