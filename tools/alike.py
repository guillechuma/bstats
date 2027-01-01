"""Mixed models for yes or no, counts and hits of trials with 18 digits, by Newton's method on all unknowns at once and with far more places for each subject
than lib/alike.blood."""
import math
import mpmath as mp
import numpy as np
from scipy import optimize, stats

L = np.longdouble
# Evenly spaced places have an error of exp(-2 pi d / step), with d how far off the real line the likelihood stays smooth: far below 1e-18 with these steps.
PLACES = np.arange(-13, 13.0001, 0.125, dtype=L)
# An interval that gets to bases this far apart has no end, by the rule of lib/alike.blood. There can be one further out, at odds of 1e-20 or so.
BOUNDLESS = 20


class Alike:
    """`ys` are pairs of hits and misses, or of events and the log of the exposure. `sd` is of the bases of subjects, and the last of the unknowns."""
    def __init__(self, columns, ys, subject, counts, dispersion=1):
        n = len(ys); C = np.array(columns, L).reshape(len(columns), n).T; self.mean, self.size = C.mean(0), C.std(0)
        self.X = np.hstack([np.ones((n, 1), L), (C - self.mean) / self.size]); self.counts = counts
        a, b = np.array(ys, L).T; self.a, self.b = (a / dispersion, b - np.log(L(dispersion))) if counts else (a / dispersion, b / dispersion)
        self.who = [np.flatnonzero(np.array(subject) == s) for s in dict.fromkeys(subject)]

    def says(self, i, t):
        """The log of the likelihood of rows, how it changes with their logs `t`, and how much less that is for higher ones."""
        a, b = (v[i].reshape(-1, *[1] * (t.ndim - 1)) for v in (self.a, self.b))
        if self.counts: m = np.exp(t + b); return a * (t + b) - m, a - m, m
        hit, miss = 1 / (1 + np.exp(-t)), 1 / (1 + np.exp(t)); return -a * np.logaddexp(L(0), -t) - b * np.logaddexp(L(0), t), a * miss - b * hit, (a + b) * hit * miss

    def look(self, free, sd=None):
        """Minus the log of the likelihood, its slopes and its bends. With `sd` that is known."""
        p = self.X.shape[1]; free = np.array(free, L); beta, s = free[:p], free[p] if sd is None else L(sd); value, slope, bend = L(0), np.zeros(p + 1, L), np.zeros((p + 1, p + 1), L)
        for i in self.who:
            t, X = self.X[i] @ beta, self.X[i]; u, low, high = L(0), L(-1e6), L(1e6)
            for _ in range(400):
                # Newton's method, or halving where that leads outside of where the slope changes its sign.
                _, g, b = self.says(i, t + s * u); b = 1 + s * s * b.sum(); pull = s * g.sum() - u; wide = 1 / np.sqrt(b); low, high = (u, high) if pull > 0 else (low, u); new = u + pull / b
                if abs(new - u) < 1e-9 * wide: break
                if not low < new < high or abs(new - u) > 1: new = u + np.sign(pull) * min(L(1), (high - low) / 2)
                u = new if low < new < high else (low + high) / 2
            # Beyond the middle a subject with nothing but hits goes on as far as the normal distribution does.
            far = np.concatenate([u + wide * PLACES]) if s * wide < 0.5 else np.arange(u - 13, u + 13, min(0.125, float(0.16 / s)), dtype=L)
            l, g, b = self.says(i, t[:, None] + s * far[None, :]); q = l.sum(0) - far * far / 2; top = q.max(); w = np.exp(q - top); all_ = w.sum()
            value -= top + np.log(all_ * (far[1] - far[0]) / np.sqrt(2 * L(np.pi))); w /= all_
            G = np.vstack([X.T @ g, g.sum(0) * far]); m = G @ w; slope -= m; bend -= (G * w) @ G.T - np.outer(m, m)
            Z = np.concatenate([np.repeat(X[:, :, None], len(far), 2), np.repeat(far[None, None, :], len(i), 0)], 1); bend += np.einsum("jak,jk,jbk->ab", Z, b * w, Z)
        return (value, slope, bend) if sd is None else (value, slope[:p], bend[:p, :p])

    def kept(self, free):
        """`look`, but rising from 3 times BOUNDLESS on. Each look further out takes longer, without end, and what is there is settled already."""
        over = abs(float(free[-1])) - 3 * BOUNDLESS
        if over <= 0: return self.look(free)
        sign = np.sign(float(free[-1])); free = np.append(free[:-1], sign * 3 * BOUNDLESS); v, g, H = self.look(free); g = g.copy(); g[-1] = sign * 2 * over; return v + over ** 2, g, H

    def best(self, start=None, hold=None, tries=(1.0, 0.2, 3.0, 6.0, 15.0)):
        """The lowest point. `hold` is a pair of weights for the unknowns and the value of that sum."""
        p = self.X.shape[1]; found = None
        base = [0.0] * p
        for sd in (0.0,) + tuple(tries):
            K = np.eye(p) if hold is None else np.linalg.svd(np.array(hold[0], float)[None, :])[2][1:].T; at0 = np.zeros(p) if hold is None else np.array(hold[0], float) * float(hold[1]) / float(np.dot(hold[0], hold[0]))
            wide = K if sd == 0 else np.block([[K, np.zeros((p, 1))], [np.zeros((1, K.shape[1])), np.ones((1, 1))]]); off = at0 if sd == 0 else np.append(at0, 0)
            f = lambda z: (lambda r: (float(r[0]), (wide.T @ r[1].astype(float))))(self.look(off + wide @ z, 0) if sd == 0 else self.kept(off + wide @ z))
            z0 = wide.T @ (np.append(base, sd)[:len(off)] - off) if start is None else wide.T @ (np.append(start[:p], sd if sd == 0 else start[p] or sd)[:len(off)] - off)
            r = optimize.minimize(f, z0, jac=True, method="BFGS", options=dict(gtol=1e-6)); z = r.x.astype(L)
            for _ in range(6):
                if sd != 0 and abs(float((off + wide @ z)[-1])) > 2.9 * BOUNDLESS: break
                v, g, H = self.look(off.astype(L) + wide.astype(L) @ z, 0 if sd == 0 else None); g, H = wide.T @ g, (wide.T @ H @ wide).astype(float)
                if np.linalg.eigvalsh(H)[0] <= 0: break
                z = z - np.linalg.solve(H, g.astype(float))
            v = (self.look(off.astype(L) + wide.astype(L) @ z, 0) if sd == 0 else self.kept(off.astype(L) + wide.astype(L) @ z))[0]; full = off + wide @ z; full = np.append(full, 0) if sd == 0 else np.append(full[:p], abs(full[p]))
            if found is None or v < found[0] - 1e-15 * abs(v): found = (v, full)
        return found

    def near(self, start, hold):
        """The lowest point that Newton's method gets to from `start`, which is much faster than `best` when that is close. None when it leads away."""
        p = self.X.shape[1]; w = np.array(hold[0], L); K = np.linalg.svd(w.astype(float)[None, :])[2][1:].T.astype(L); K -= np.outer(w, w @ K) / (w @ w); z = np.array(start, L).copy(); z[:p] += w * (L(hold[1]) - w @ z[:p]) / (w @ w)
        if z[p] == 0: return None
        wide = np.block([[K, np.zeros((p, 1), L)], [np.zeros((1, p - 1), L), np.ones((1, 1), L)]]); last = None
        for _ in range(30):
            v, g, H = self.look(z); g, H = wide.T @ g, (wide.T @ H @ wide).astype(float)
            if np.linalg.eigvalsh(H)[0] <= 0 or (last is not None and v > last + 1e-9): return None
            step = np.linalg.solve(H, g.astype(float)); last = v
            if np.abs(step).max() > 3: return None
            z = z - wide @ step.astype(L)
            if np.abs(step).max() < 1e-13: return (self.look(z)[0], z) if z[p] > 1e-3 else None
        return None

    def place(self, weights, start=0):
        """What the unknowns have to be weighted by for this much of the intercept and of each predictor."""
        w = np.array(weights, L) / self.size; return np.append(L(start), w - (start * self.mean / self.size if start else 0))


def differ(M, free, x, single):
    """How much what `x` does seems to differ from subject to subject, in standard errors. `single` is for rows that are one yes or no."""
    p = M.X.shape[1]; beta, sd = free[:p], free[p]; x = np.array(x, L); total = size = L(0)
    for i in M.who:
        t = M.X[i] @ beta; far = np.arange(-13, 13, 0.01, dtype=L) * sd if sd > 0 else np.zeros(1, L)
        l, g, b = M.says(i, t[:, None] + far[None, :]); q = l.sum(0) - (far * far / (2 * sd * sd) if sd > 0 else 0); w = np.exp(q - q.max()); w /= w.sum()
        around = x[i] - (x[i] @ (b @ w)) / (b @ w).sum(); G = around @ g; I = (around * around) @ b; total += (G * G - I) @ w; size += 2 * (I @ w) ** 2 + (((around ** 4) @ (b * (1 - 6 * b))) @ w if single else 0)
    return total / np.sqrt(size)


def spread(columns, ys, subject, counts):
    """How much rows vary around the base that fits their own subject best, next to independent events or trials, with the coefficients of a model that takes them to be that."""
    M = Alike(columns, ys, subject, counts); beta = M.best()[1][:-1]; off = expected = L(0); df = 0
    for i in M.who:
        a, b = M.a[i], M.b[i]
        if a.sum() == 0 or (not counts and b.sum() == 0): continue
        t, at, wide = M.X[i] @ beta, L(0), L(2)
        for _ in range(400):
            _, g, h = M.says(i, t + at); step = g.sum() / h.sum(); step = max(min(step, wide), -wide); at += step
            if abs(step) < 1e-18 * max(1, abs(at)): break
        _, g, h = M.says(i, t + at); off += (g * g).sum(); expected += (h - h * h / h.sum()).sum(); df += len(i) - 1
    return off / expected * df / (df - inside_of(columns, subject))


def inside_of(columns, subject):
    """How many of the columns change in rows of the same subject."""
    return sum(any(len({c[i] for i in range(len(c)) if subject[i] == s}) > 1 for s in set(subject)) for c in columns)


def solved(columns, ys, subject, counts, measured=False, level=0.95, single=False):
    """All that lib/alike.blood says about a model."""
    D = spread(columns, ys, subject, counts) if measured else L(1); M = Alike(columns, ys, subject, counts, D); p = len(columns); v, f = M.best(); own = inside_of(columns, subject); k = len(set(subject)); out = {}
    df = (k - 1 - (p - own), len(ys) - k - own)
    def root(place, value, start=f): r = M.near(start, (place, value)) or M.best(start=start, hold=(place, value), tries=(max(float(start[-1]), 0.1), 2 * float(start[-1]) + 1)); return np.sqrt(max(L(0), 2 * (r[0] - v))), r[1]
    def ends(place, free):
        at = L(place @ f[:-1]); q = stats.t.isf((1 - level) / 2, free); found = [at]
        for way in (-1, 1):
            near, far, step = at, None, L(1); start = f
            while far is None and start[-1] < BOUNDLESS:
                z, there = root(place, near + way * step, start)
                if z < q: near += way * step; start = there; step *= 2
                else: far, beyond = near + way * step, there
            # Which side of the rule the end is on, before looking for its digits: those far out take minutes.
            while far is not None and start[-1] < BOUNDLESS <= beyond[-1]:
                middle = (near + far) / 2; z, there = root(place, middle, start)
                if z < q: near, start = middle, there
                else: far, beyond = middle, there
            if start[-1] >= BOUNDLESS: found.append(L(way * np.inf)); continue
            g = lambda x: float(root(place, L(x), start)[0]) - q; x = L(optimize.brentq(g, float(near), float(far), xtol=1e-9))
            for _ in range(3): d = L(1e-6); z = root(place, x, start)[0]; x -= (z - q) / ((root(place, x + d, start)[0] - root(place, x - d, start)[0]) / (2 * d))
            found.append(x)
        return found
    out["dispersion"], out["sd"], out["df"], out["coefficients"] = D, f[-1], list(df), [f[1 + j] / M.size[j] for j in range(p)]; out["intercept"] = M.place([0] * p, 1) @ f[:-1]; out["tests"] = []
    for j in range(p):
        place = M.place([1.0 if i == j else 0.0 for i in range(p)]); free = df[1] if inside_of([columns[j]], subject) else df[0]; z = root(place, L(0))[0]
        out["tests"].append([np.exp(x) for x in ends(place, free)] + [2 * stats.t.sf(float(z), free), z if place @ f[:-1] > 0 else -z])
    out["differ"] = [differ(M, f, c, single) for c in columns if inside_of([c], subject)]
    chance = (lambda x: np.exp(x)) if counts else (lambda x: 1 / (1 + np.exp(-x))); out["middle"] = [chance(x) for x in ends(M.place([0] * p, 1), df[0])]
    # The average over all subjects, by an integral with 30 digits.
    with mp.workdps(30):
        middle, sd = (mp.mpf(np.format_float_positional(v, 21)) for v in (out["intercept"], out["sd"]))
        out["average"] = mp.exp(middle + sd**2 / 2) if counts else mp.quad(lambda z: mp.npdf(z) / (1 + mp.exp(-middle - sd * z)), range(-12, 13))
    alone = Alike([M.X[:, 1]], ys, subject, counts, D).best(hold=((0, 1), 0))[0]; F = 2 * (alone - v) / p; free = df[1] if own == p else df[0]; out["overall"] = [stats.f.sf(float(F), p, free), F]
    if not measured:
        a, b = np.array(ys, L).T; lg = np.vectorize(lambda x: L(str(mp.loggamma(mp.mpf(repr(x)[len("np.longdouble('"):-2]) + 1))))
        out["log_likelihood"] = -v - lg(a).sum() if counts else -v + (lg(a + b) - lg(a) - lg(b)).sum()
    return {k: [[float(y) for y in x] if isinstance(x, list) else float(x) for x in v] if isinstance(v, list) else float(v) for k, v in out.items()}
