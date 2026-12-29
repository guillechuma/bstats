"""Logistic, binomial, Poisson, negative binomial and gamma regression with 18 digits, by other steps than bstats: normal equations on scaled columns, and each
end of an interval as one system of equations (Venzon and Moolgavkar). Used by update_test_answers.py and verify."""
import math
import mpmath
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


class Amounts:
    """Values above 0 whose standard deviation is the same share of the mean everywhere. The log of the likelihood is minus half the deviance."""
    def __init__(self, values): self.logs = np.log(np.array(values, L))

    def look(self, X, beta):
        t = self.logs - X @ beta
        with np.errstate(over="ignore", invalid="ignore"):
            times = np.exp(t)
            return -(np.expm1(t) - t).sum(), X.T @ np.expm1(t), (X * times[:, None]).T @ X


class Trials:
    """Hits and misses, and whether their spread is measured."""
    def __init__(self, hits, trials, measured):
        self.hits, self.all, self.measured = np.array(hits, L), np.array(trials, L), measured
        self.misses = self.all - self.hits
        with mpmath.workdps(40): self.usual = np.array([L(mpmath.nstr(mpmath.loggamma(n + 1) - mpmath.loggamma(h + 1) - mpmath.loggamma(n - h + 1), 25)) for h, n in zip(hits, trials)], L)

    def look(self, X, beta):
        t = X @ beta
        with np.errstate(over="ignore", invalid="ignore"):
            hit, miss = 1 / (1 + np.exp(-t)), 1 / (1 + np.exp(t))
            each = self.usual - self.hits * np.logaddexp(L(0), -t) - self.misses * np.logaddexp(L(0), t)
            return each.sum(), X.T @ (self.hits * miss - self.misses * hit), (X * (self.all * hit * miss)[:, None]).T @ X


class Clumps(Counts):
    """Counts with a variance of mean + clumping * mean², where the clumping is the most likely one for every model. The rising factorials are plain
    sums over the events, so there is no gamma function. Goes through many clumpings, since there can be more than one top. The search has 15 digits,
    and its last steps, for all unknowns at once, have 18."""
    def __init__(self, events, exposure, digits=L):
        super().__init__(events, exposure, False)
        self.events, self.logs, self.usual, self.digits = self.events.astype(digits), self.logs.astype(digits), self.usual.astype(digits), digits
        self.kinds, self.times = np.unique(self.events, return_counts=True)
        self.risen, self.below = (None, None), np.arange(int(self.kinds[-1]), dtype=digits)
        self.tries = [0.0, *np.exp(np.linspace(math.log(0.02 / float(self.kinds[-1])), math.log(300), 30))]
        if digits is L: self.quick = Clumps(events, exposure, float)

    def rising(self, a):
        """The log of (1 + a) (1 + 2 a) .. up to each count, all together, with its slope and bend in a."""
        if self.risen[0] != a:
            at = [0, *self.kinds.astype(int)]
            each = [np.log1p(a * self.below), self.below / (1 + a * self.below), -(self.below / (1 + a * self.below)) ** 2]
            # Sums of parts, because one that takes every term in turn loses digits.
            self.risen = a, [(np.cumsum([v[i:j].sum() for i, j in zip(at, at[1:])]) * self.times).sum() for v in each]
        return self.risen[1]

    def whole(self, X, beta, a, start):
        """The log of the likelihood, its slopes and minus its bends, with the clumping as the last unknown."""
        t, y = X @ beta + start + self.logs, self.events
        with np.errstate(over="ignore", invalid="ignore"):
            m = np.exp(t)
            c, up, v = 1 + a * m, self.rising(a), a * m
            # ln(1 + v) / a and what it does with a, by series where v is small.
            plain = [np.log1p(v) / a, (m / c - np.log1p(v) / a) / a, (2 * np.log1p(v) / a - 2 * m / c - a * (m / c) ** 2) / a**2] if a else [m, m, m]
            if a * m.min() < 0.01:
                one = self.digits(1)
                for i, f in enumerate((lambda j: one / (j + 1), lambda j: -one * (j + 1) / (j + 2), lambda j: one * (j + 1) * (j + 2) / (j + 3))):
                    plain[i] = np.where(v < 0.01, sum((-v) ** j * f(j) for j in range(10)) * m ** (i + 1), plain[i])
            l = up[0] + (y * (t - np.log(c)) - plain[0] - self.usual).sum()
            slopes = np.append(X.T @ ((y - m) / c), up[1] - (y * m / c + plain[1]).sum())
            mixed = X.T @ ((y - m) * m / c**2)
            bends = np.vstack([np.column_stack([(X * (m * (1 + a * y) / c**2)[:, None]).T @ X, mixed]), np.append(mixed, -up[2] - (y * (m / c) ** 2 - plain[2]).sum())])
        return l, slopes, bends

    def known(self, X, a, start, beta):
        """The best coefficients for one clumping."""
        first = self.whole(X, beta, a, start)[0] if len(beta) else 0
        try: found = self.straight(X, a, start, beta)
        except np.linalg.LinAlgError: return self.careful(X, a, start, beta)
        # Straight steps can jump to where the numbers are too large, and stay there.
        return found if not len(beta) or self.whole(X, found, a, start)[0] >= first - 1e-6 * abs(first) else self.careful(X, a, start, beta)

    def straight(self, X, a, start, beta):
        for _ in range(100 if len(beta) else 0):
            now, up, bends = self.whole(X, beta, a, start)
            step, part = np.linalg.solve(bends[:-1, :-1], up[:-1]), 1.0
            gain = up[:-1] @ step
            while part > 1e-6 and gain > 1e-9 and not self.whole(X, beta + part * step, a, start)[0] >= now: part /= 2
            beta = beta + part * step
            if gain < 1e-18: break
        return beta

    def careful(self, X, a, start, beta):
        """The same with steps that only go up (Levenberg and Marquardt). For one clumping there is one top, so they get there from anywhere."""
        calm, (now, up, bends) = 1.0, self.whole(X, beta, a, start)
        for _ in range(3000):
            step = np.linalg.solve(bends[:-1, :-1] + calm * np.eye(len(beta)), up[:-1])
            there = self.whole(X, beta + step, a, start)
            if there[0] >= now:
                beta, (now, up, bends), calm = beta + step, there, calm / 10
                if up[:-1] @ step < 1e-18: break
            else:
                calm *= 10
                if calm > 1e40: break
        return beta

    def search(self, X, start, near=None):
        """With 15 digits. With `near`, only the top around there."""
        beta = np.linalg.solve(X.T @ X, X.T @ (math.log(self.events.sum() / np.exp(self.logs).sum()) - start)) if X.shape[1] else np.zeros(0)
        found = []
        def look(a, beta):
            """With large clumping the steps can run off to where there are no numbers."""
            try: beta = self.known(X, a, start, beta)
            except np.linalg.LinAlgError: return None
            l, up, _ = self.whole(X, beta, a, start)
            return (a, beta, l, up) if np.isfinite(l) and np.isfinite(up).all() else None
        order = (near * 1.3, near * 0.75) if near else self.tries[::-1]
        for a in order:
            there = look(a, beta)
            if there: found.append(there); beta = there[1]
        found.reverse()
        # From the best place for a little less clumping they mostly don't.
        for a in [] if near or not found else [a for a in self.tries if a > found[-1][0]]:
            there = look(a, found[-1][1])
            if there: found.append(there)
        if near and (len(found) < 2 or not found[0][3][-1] > 0 >= found[1][3][-1]): return self.search(X, start)
        out = [(l, b, a) for a, b, l, up in found[:1] if up[-1] <= 0]
        for (a, _, _, up), (c, b, _, down) in zip(found, found[1:]):
            if not up[-1] > 0 >= down[-1]: continue
            low, high, at = a, c, (a + c) / 2
            for _ in range(60):
                b = self.known(X, at, start, b)
                l, up, bends = self.whole(X, b, at, start)
                if up[-1] > 0: low = at
                else: high = at
                bend = bends[-1, -1] - (bends[-1, :-1] @ np.linalg.solve(bends[:-1, :-1], bends[:-1, -1]) if len(b) else 0)
                to = at + up[-1] / bend if bend > 0 else low
                if not low < to < high: to = (low + high) / 2
                if abs(to - at) < 1e-9 * at: break
                at = to
            out.append((l, b, at))
        return max(out, key=lambda v: v[0])

    def best(self, X, start=0):
        """Coefficients, the log of the likelihood and the clumping. `start` is added to the log of every rate."""
        start = np.zeros(len(X), L) + start
        _, b, a = self.quick.search(X.astype(float), start.astype(float))
        b, a, on = b.astype(L), L(a), len(b) + (a > 0)
        for _ in range(4):
            _, up, bends = self.whole(X, b, a, start)
            step = solve(bends[:on, :on], up[:on]) if on else []
            b, a = b + step[:len(b)], a + (step[-1] if a > 0 else 0)
        return b, self.whole(X, b, a, start)[0], a

    def climb(self, X): return self.best(X)[:2]

    def end(self, X, beta, best, z):
        """Where the signed root is z, by the slope of the top along the first coefficient, or by halving. Values further out can fit again with another
        clumping. For each clumping what fits is in one piece around its best model, so when that is further out, the search goes on from there."""
        D, quick, way, goal = X.astype(float), self.quick, float(np.sign(z)), float(best)
        def off(v, near=None):
            l, b, a = quick.search(D[:, 1:], v * D[:, 0], near)
            root = math.sqrt(max(2 * (goal - l), 0))
            return root - abs(z), abs(quick.whole(D, np.append(v, b), a, 0)[1][0]) / max(root, 1e-9), b, a
        def tops():
            for a in quick.tries:
                try: b = quick.known(D, a, np.zeros(len(D)), beta.astype(float)); l = quick.whole(D, b, a, 0)[0]
                except np.linalg.LinAlgError: continue
                if 2 * (goal - l) < z * z: yield float(b[0])
        def reached(begin, tries=(True, False)):
            for near in tries:
                low, far, size, last = begin, None, 0.1, None
                at = low + way * size
                while far is None:
                    value, slope, b, last = off(at, last if near else None)
                    if value >= 0: far = at
                    else: low, size = at, size * 2; at = begin + way * size
                    if size > 1e4: return way * math.inf, b, last
                for _ in range(60):
                    to = at - way * value / slope
                    if not min(low, far) < to < max(low, far): to = (low + far) / 2
                    done, at = abs(to - at) < 1e-9 * max(1, abs(at)), to
                    value, slope, b, last = off(at, last if near else None)
                    if value >= 0: far = at
                    else: low = at
                    if done: break
                # The top that was followed may not be the highest one any more.
                if not near or abs(off(at)[0]) < 1e-7: break
            return at, b, last
        at, b, last = reached(float(beta[0])); others = list(tops())
        while math.isfinite(at) and (more := [v for v in others if way * (v - at) > 1e-9 * max(1, abs(at))]): at, b, last = reached(max(more, key=lambda v: way * v), (False,))
        if not math.isfinite(at): return L(at)
        b, a = np.append(at, b).astype(L), L(last)
        on = len(b) + (a > 0)
        for _ in range(5):
            l, up, bends = self.whole(X, b, a, 0)
            step = solve(np.vstack([up[:on], -bends[1:on, :on]]), np.concatenate([[best - L(z) ** 2 / 2 - l], -up[1:on]]))
            b, a = b + step[:len(b)], a + (step[-1] if a > 0 else 0)
        assert max(abs(step)) < 1e-11 * max(1, max(abs(b))), "no end"
        return b[0]


def climb(X, y):
    if hasattr(y, "climb"): return y.climb(X)
    beta = np.zeros(X.shape[1], L)
    if hasattr(y, "begin"): beta = solve(X.T @ X, X.T @ y.begin())
    if isinstance(y, Counts): beta = solve(X.T @ X, X.T @ np.full(len(X), np.log(y.events.sum() / np.exp(y.logs).sum())))
    if isinstance(y, Amounts): beta = solve(X.T @ X, X.T @ np.full(len(X), np.log(np.exp(y.logs).mean())))
    for _ in range(200):
        now, up, bends = parts(X, y, beta)
        step = solve(bends, up)
        while not parts(X, y, beta + step)[0] >= now and up @ step > 1e-20: step = step / 2
        beta = beta + step
        if up @ step < 1e-34: break
    return beta, parts(X, y, beta)[0]


def held(X, y, value, near=None):
    """The highest log of the likelihood when the first coefficient has this value (Levenberg and Marquardt), and where that is. There is one top, so
    `near` only says where to start."""
    rest = np.zeros(X.shape[1] - 1, L) if near is None else near[1:]
    # Steps between ordered categories have to stay in order.
    if hasattr(y, "begin"): rest = solve(X[:, 1:].T @ X[:, 1:], X[:, 1:].T @ (y.begin() - L(value) * X[:, 0]))
    b, calm = np.concatenate([[L(value)], rest]), L(1)
    now, up, bends = parts(X, y, b)
    still = 0
    for _ in range(3000):
        step = np.concatenate([[L(0)], solve(bends[1:, 1:] + calm * np.eye(len(b) - 1), up[1:])])
        l, u, h = parts(X, y, b + step)
        if l >= now:
            # The log of a likelihood of thousands of trials has no digits left for smaller gains.
            still = still + 1 if l - now <= 4 * np.finfo(L).eps * abs(now) else 0
            b, now, up, bends, calm = b + step, l, u, h, calm / 10
            if up[1:] @ step[1:] < 1e-34 and max(abs(up[1:])) < 1e-15 or still >= 8: break
        else:
            calm *= 10
            if calm > 1e30: break
    return now, b


def halved_end(X, y, start, best, z):
    """The same as `end` by halving, which is slow but can't miss where the likelihood has a sharp corner."""
    goal, near, far = best - L(z) ** 2 / 2, L(start), L(start) + np.sign(z)
    now, at = held(X, y, far)
    while now > goal:
        near, far = far, start + 2 * (far - start)
        now, at = held(X, y, far, at)
    for _ in range(70):
        middle = (near + far) / 2
        now, at = held(X, y, middle, at)
        near, far = (middle, far) if now > goal else (near, middle)
    return (near + far) / 2


def end(X, y, beta, best, bends, z):
    """Where the first coefficient is as unlikely as z standard errors, with the others as likely as they can be."""
    if hasattr(y, "end"): return y.end(X, beta, best, z)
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


def clumped(columns, events, exposure, level, tail, q, some, weights=None):
    return model(columns, Clumps(events, exposure), level, tail, q, some, weights)


def binomial(columns, hits, trials, measured, level, tail, q, some, weights=None):
    return model(columns, Trials(hits, trials, measured), level, tail, q, some, weights)


def gamma(columns, values, level, tail, q, some, weights=None):
    return model(columns, Amounts(values), level, tail, q, some, weights)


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
        if isinstance(y, Clumps):
            _, null, _ = y.best(ones)
            out["clumping"] = y.best(design)[2]
            out["dispersion"] = ((e - mean) ** 2 / mean / (1 + out["clumping"] * mean)).sum() / (n - k - 1)
        if y.measured: wide, df = float(np.sqrt(out["dispersion"])), n - k - 1
    elif isinstance(y, Trials):
        log = lambda v, of: np.log(np.where(v > 0, v / of, 1))
        top = (y.usual + y.hits * log(y.hits, y.all) + y.misses * log(y.misses, y.all)).sum()
        null = parts(ones, y, np.log(y.hits.sum(keepdims=True) / y.misses.sum()))[0]
        # Not as 1 - hit, which is 0 when a hit is all but sure.
        hit, miss = 1 / (1 + np.exp(-(design @ beta))), 1 / (1 + np.exp(design @ beta))
        out["dispersion"] = ((y.hits * miss - y.misses * hit) ** 2 / (y.all * hit * miss)).sum() / (n - k - 1)
        if y.measured: wide, df = float(np.sqrt(out["dispersion"])), n - k - 1
    elif isinstance(y, Amounts):
        null = parts(ones, y, np.log(np.exp(y.logs).mean(keepdims=True)))[0]
        df = n - k - 1
        wide = out["variation"] = float(np.sqrt((np.expm1(y.logs - design @ beta) ** 2).sum() / df))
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
    def noted(name, bends, unit=1):
        # An estimate with an error of thousands lies in a direction that is all but flat, where no method in double precision finds many digits of it.
        se = float(np.sqrt(abs(solve(bends, np.eye(len(bends))[0])[0]))) / float(unit)
        if se > 1e4: out[f"{name}.se"] = se

    def ratio(D, unit, name):
        """About the first column of D, which is `unit` times as large as the one that is asked about."""
        b, _ = climb(D, y)
        bends = parts(D, y, b)[2]
        z = float(np.sign(b[0]) * np.sqrt(2 * max(best - climb(D[:, 1:], y)[1], 0))) / wide
        noted(name, bends, unit)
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
    noted("at", bends)
    for name, v in (("value", b[0]), ("low", end(D, y, b, best, bends, -z)), ("high", end(D, y, b, best, bends, z))): out[f"at.{name}"] = np.exp(v) if isinstance(y, (Counts, Amounts)) else 1 / (1 + np.exp(-v))
    return {k: float(v) for k, v in out.items()}
