"""Mixed models with 18 digits, on the covariances of all rows at once and by far more starts than lib/mixed.blood."""
import numpy as np
from scipy import linalg, optimize, stats

L = np.longdouble


class Together(ArithmeticError):
    """Other variances make the data as likely."""


def inverse(a):
    """The inverse of a symmetric positive matrix, and the log of its determinant."""
    a = a.copy(); n = len(a); ln = L(0)
    for k in range(n):
        d = a[k, k]
        if not d > 0: raise ArithmeticError("not positive")
        ln += np.log(d); row = a[k] / d; col = a[:, k].copy(); col[k] = 0
        a -= np.outer(col, row); a[k] = row; a[:, k] = -col / d; a[k, k] = 1 / d
    return (a + a.T) / 2, ln


class Model:
    """`subjects` has for each kind the subject of every row, and the columns whose slope varies."""
    def __init__(self, columns, y, subjects):
        n = len(y); C = np.array(columns, L).reshape(len(columns), n).T; self.mean = C.mean(0); self.sd = C.std(0)
        self.X = np.hstack([np.ones((n, 1), L), (C - self.mean) / self.sd]); self.n, self.p = self.X.shape
        y = np.array(y, L); self.middle = y.mean(); self.size = y.std(); self.y = (y - self.middle) / self.size
        self.tables, self.where, self.parts = [np.eye(n, dtype=L)], [], []
        for of, varying in subjects:
            same = (np.array(of)[:, None] == np.array(of)[None, :]).astype(L); z = [np.ones(n, L)] + [self.X[:, 1 + v] for v in varying]; at = {}
            for i in range(len(z)):
                for j in range(i + 1): at[i, j] = len(self.tables); self.tables.append(same * (np.outer(z[i], z[i]) if i == j else np.outer(z[i], z[j]) + np.outer(z[j], z[i])))
            self.where.append((len(z), at)); self.parts.append((same, np.array(z).T))
        self.many = len(self.tables)

    def variances(self, free):
        """From a number for each of them: the log of the residual sd, and the triangles whose squares are the covariances."""
        v = np.zeros(self.many, L); v[0] = np.exp(2 * free[0]); J = np.zeros((self.many, self.many), L); J[0, 0] = 2 * v[0]; twice = [np.zeros((self.many, self.many), L) for _ in v]; twice[0][0, 0] = 4 * v[0]
        for size, at in self.where:
            for (i, j), a in at.items():
                for k in range(j + 1): s, t = at[i, k], at[j, k]; v[a] += free[s] * free[t]; J[a, s] += free[t]; J[a, t] += free[s]; twice[a][s, t] += 1; twice[a][t, s] += 1
        return v, J, twice

    def turned(self, v):
        """The tables along the axes of what bases and slopes have in common, which say the same and lose fewer digits, and those axes."""
        out, axes = [self.tables[0]], []
        for (size, at), (same, z) in zip(self.where, self.parts):
            G = np.array([[v[at[max(i, j), min(i, j)]] for j in range(size)] for i in range(size)]); A = np.linalg.eigh(G.astype(float))[1][:, ::-1].astype(L)
            for i in range(size):
                for j in range(i): A[:, i] -= (A[:, i] @ A[:, j]) * A[:, j]
                A[:, i] /= np.sqrt(A[:, i] @ A[:, i])
            z = z @ A; axes.append(A)
            for i in range(size):
                for j in range(i + 1): out.append(same * (np.outer(z[:, i], z[:, i]) if i == j else np.outer(z[:, i], z[:, j]) + np.outer(z[:, j], z[:, i])))
        return out, axes

    def look(self, v, bends=True):
        """Minus twice the log of the restricted likelihood, its slopes and bends by the variances, and the parts they come from."""
        V = sum(a * t for a, t in zip(v, self.tables)); W, ln = inverse(V); WX = W @ self.X; C, ln2 = inverse(self.X.T @ WX)
        P = W - WX @ C @ WX.T; Py = P @ self.y; f = ln + ln2 + self.y @ Py + (self.n - self.p) * np.log(2 * np.pi * L(1))
        if not bends: return f
        PT = [P @ t for t in self.tables]; g = np.array([np.trace(a) - Py @ t @ Py for a, t in zip(PT, self.tables)])
        H = np.array([[-(a * b.T).sum() + 2 * (Py @ s @ P @ t @ Py) for b, t in zip(PT, self.tables)] for a, s in zip(PT, self.tables)])
        return f, g, H, W, WX, C

    def rough(self):
        """What the search makes smaller, with ordinary digits: minus twice the log of the restricted likelihood, and its slopes."""
        T, X, y = np.array(self.tables, float), self.X.astype(float), self.y.astype(float)
        def plain(free):
            v, J, _ = self.variances(free.astype(L)); V = np.tensordot(v.astype(float), T, 1)
            try: np.linalg.cholesky(V); W = np.linalg.inv(V); WX = W @ X; A = X.T @ WX; np.linalg.cholesky(A)
            except np.linalg.LinAlgError: return 1e10, np.zeros(self.many)
            P = W - WX @ np.linalg.solve(A, WX.T); Py = P @ y; g = np.array([(P * t).sum() - Py @ t @ Py for t in T])
            f = np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + y @ Py + (self.n - self.p) * np.log(2 * np.pi)
            return (f, J.T.astype(float) @ g) if np.isfinite(f) and np.isfinite(g).all() else (1e10, np.zeros(self.many))
        return plain

    def nothing_left(self, top, starts=60):
        """Whether the data is as likely with nothing left inside subjects as at `top`, or gets likelier without end on the way there."""
        plain, r, held = self.rough(), np.random.default_rng(2), []
        for inside in (1e-6, 1e-8):
            def there(rest): f, g = plain(np.r_[np.log(inside) / 2, rest]); return f, g[1:]
            with np.errstate(all="ignore"): held.append(min(optimize.minimize(there, r.normal(0, .7, self.many - 1), jac=True, method="L-BFGS-B").fun for _ in range(starts)))
        return held[1] < 1e9 and (held[0] - held[1] > 1 or held[1] < float(self.look(top, False)) + (1e-2 if top[0] < 1e-6 else -1e-4))

    def fit(self, starts=None, seed=1, near=None):
        """The most likely variances. `near` has the sds of the residuals and of each kind, to climb from as well: a narrow top can be missed from everywhere else."""
        # Few rows can have a narrow top that `lme4` misses as well, and are quick to search.
        starts = starts or (200 if self.n <= 30 else 60 if self.n <= 80 else 20)
        r = np.random.default_rng(seed); best = None
        # The search has ordinary digits, and only the last steps have all of them.
        plain = self.rough()
        for s in range(starts + (near is not None)):
            free = r.normal(0, .7, self.many) if s else np.full(self.many, .3); free[0] = -abs(free[0])
            if s == starts: free = np.array(near, float) / float(self.size); free[0] = np.log(free[0])
            with np.errstate(all="ignore"): o = optimize.minimize(plain, free, jac=True, method="BFGS", options=dict(gtol=1e-7, maxiter=300))
            if best is None or o.fun < best.fun - 1e-9: best = o
        return self.settled(self.climbed(best.x.astype(L)))

    def settled(self, v):
        """The last steps along those axes. Where bases hardly differ, how they go together with slopes is so flat otherwise that the steps stop short."""
        tables, axes = self.turned(v); free = np.zeros(self.many, L); free[0] = np.log(v[0]) / 2; common = lambda v, size, at: np.array([[v[at[max(i, j), min(i, j)]] for j in range(size)] for i in range(size)])
        for (size, at), A in zip(self.where, axes):
            for i, s in enumerate(np.diag(A.T @ common(v, size, at) @ A)): free[at[i, i]] = np.sqrt(max(s, L(0)))
        plain, self.tables = self.tables, tables
        try: there = self.climbed(free)
        except ArithmeticError: return v
        finally: self.tables = plain
        out = there.copy()
        for (size, at), A in zip(self.where, axes):
            G = A @ common(there, size, at) @ A.T
            for (i, j), a in at.items(): out[a] = G[i, j]
        return out

    def climbed(self, free):
        """The variances at the top near these numbers."""
        for _ in range(40):
            v, J, twice = self.variances(free)
            try: f, g, H, *_ = self.look(v)
            except ArithmeticError:
                # On its way to nothing left inside subjects there is no top to step to.
                if v[0] < 1e-6 * max(v): return v
                raise
            up = J.T @ g; B = J.T @ H @ J + sum(a * t for a, t in zip(g, twice)); w, Q = np.linalg.eigh(B.astype(float)); w = np.where(abs(w) < 1e-9 * abs(w).max(), np.inf, abs(w))
            step = -(Q @ ((Q.T @ up.astype(float)) / w)).astype(L); free = free + step
            if abs(step).max() < 1e-17: break
        free[1:][abs(free[1:]) < 1e-7 * np.exp(free[0])] = 0
        return self.variances(free)[0]


def mixed(columns, y, subjects, level=.95, tail="two_sided", weights=(), some=(), at=(), variances=None, near=None):
    """All numbers of a mixed model. `variances` skips the search. `steep` is whether less than a thousandth of the largest variance is left inside
    subjects. Taking them out one by one, as lib/mixed.blood does, then loses up to that many times more digits."""
    m = Model(columns, y, subjects); v = m.fit(near=near) if variances is None else variances; f, g, H, W, WX, C = m.look(v); T = m.turned(v)[0]; k = m.p - 1; r = range(m.many)
    b = C @ (WX.T @ m.y); PX = [-(WX.T @ t @ WX) for t in T]; WT = [W @ t for t in T]
    Q = [[WX.T @ T[i] @ W @ T[j] @ WX for j in r] for i in r]
    plain = np.array([(t * t.T).sum() for t in WT])
    news = np.array([[(WT[i] * WT[j].T).sum() - 2 * np.trace(C @ Q[i][j]) + np.trace(C @ PX[i] @ C @ PX[j]) for j in r] for i in r])
    # One that the predictors take over has no effect at all.
    if not (np.diag(news) > 1e-12 * plain).all(): raise Together("a variance says nothing")
    size = np.sqrt(np.diag(news)); clear = np.linalg.eigvalsh((news / np.outer(size, size)).astype(float)).min()
    if clear < 1e-9: raise Together("the variances can't be told apart")
    loose = 2 * inverse(news / np.outer(size, size))[0] / np.outer(size, size)
    wider = C + 2 * C @ sum(loose[i, j] * (Q[i][j] - PX[i] @ C @ PX[j]) for i in r for j in r) @ C
    def part(A):
        """The share of what the others leave that these sums account for: what the lines lose when they have to be 0, next to that and all the predictors leave."""
        A = np.atleast_2d(A).astype(L); lines = m.X[:, 1:] @ b[1:]; free = linalg.null_space(A.astype(float)).astype(L)
        if free.shape[1]: Z = m.X[:, 1:] @ free; lines = lines - Z @ (inverse(Z.T @ Z)[0] @ (Z.T @ lines)); lines = lines - Z @ (inverse(Z.T @ Z)[0] @ (Z.T @ lines))
        told = (lines @ lines) / (m.n - 1); return float(told / (told + sum(apart) + v[0]))
    def judged(w, name, against=0):
        w = np.array(w, L); value = w @ b; plain = w @ C @ w; h = np.array([w @ C @ q @ C @ w for q in PX]) / plain; df = float(2 / (h @ loose @ h)); square = float(w @ wider @ w); error = np.sqrt(L(max(square, 0)) or L(np.nan)); t = float(value / error); d = stats.t(df); out = 1 - level
        value, error = float(value * m.size + (m.middle if name == "at" else 0)), float(error * m.size); u = out / 2 if tail == "two_sided" or name == "at" else out; far = d.isf(u)
        o = {f"{name}.value": value, f"{name}.error": error, f"{name}.df": df, f"{name}.firm": float(square > 0), f"{name}.low": -np.inf if tail == "less" and name != "at" else value - error * far, f"{name}.high": np.inf if tail == "greater" and name != "at" else value + error * far}
        return o if name == "at" else o | {f"{name}.stat": t, f"{name}.effect": part(w[None, 1:]), f"{name}.p": 2 * d.sf(abs(t)) if tail == "two_sided" else d.sf(t) if tail == "greater" else d.cdf(t)}
    def together(where, name):
        A = np.zeros((len(where), m.p), L); A[range(len(where)), [1 + i for i in where]] = 1; q = L(len(where)); D = A.T @ inverse(A @ C @ A.T)[0] @ A; S = [D @ C @ x @ C for x in PX]
        a1 = sum(loose[i, j] * np.trace(S[i]) * np.trace(S[j]) for i in r for j in r); a2 = sum(loose[i, j] * np.trace(S[i] @ S[j]) for i in r for j in r)
        B = (a1 + 6 * a2) / (2 * q); g = ((q + 1) * a1 - (q + 4) * a2) / ((q + 2) * a2); c = 3 * q + 2 * (1 - g); c1, c2, c3 = g / c, (q - g) / c, (q + 2 - g) / c
        mean = 1 / (1 - a2 / q); var = 2 / q * (1 + c1 * B) / ((1 - c2 * B) ** 2 * (1 - c3 * B)); rho = var / (2 * mean ** 2); df = 4 + (q + 2) / (q * rho - 1); by = df / (mean * (df - 2))
        F = by * (A @ b) @ inverse(A @ wider @ A.T)[0] @ (A @ b) / q; df, F = float(df), float(F)
        return {f"{name}.firm": float(np.linalg.eigvalsh((A @ wider @ A.T).astype(float)).min() > 0), f"{name}.stat": F, f"{name}.df2": df, f"{name}.p": stats.f(float(q), df).sf(F), f"{name}.effect": part(A[:, 1:])}
    unit = lambda j: [0] + [1 / m.sd[i] if i == j else 0 for i in range(k)]
    o = {"intercept": float(m.middle + m.size * (b[0] - (b[1:] * m.mean / m.sd).sum())), "sd": float(m.size * np.sqrt(v[0])), "ln": float(-(f + 2 * (m.n - m.p) * np.log(m.size) + 2 * np.log(m.sd).sum()) / 2)}
    told = (m.X[:, 1:] @ b[1:]).var(ddof=1) * m.n / m.n; apart = []
    for j, (size_, at_) in enumerate(m.where):
        z = [np.ones(m.n, L)] + [m.X[:, 1 + x] for x in subjects[j][1]]; apart.append(sum(v[a] * (z[i] @ z[h]) / m.n * (1 if i == h else 2) for (i, h), a in at_.items())); o[f"s{j}.sd"] = float(m.size * np.sqrt(v[at_[0, 0]]))
        for h, x in enumerate(subjects[j][1]):
            sd = np.sqrt(v[at_[h + 1, h + 1]]); o[f"s{j}.slope{h}"] = float(m.size * sd / m.sd[x])
            if sd * v[at_[0, 0]] > 0: o[f"s{j}.with{h}"] = float(v[at_[h + 1, 0]] / sd / np.sqrt(v[at_[0, 0]]))
    for j, a in enumerate(apart): o[f"s{j}.share"] = float(a / (sum(apart) + v[0]))
    whole = told + sum(apart) + v[0]; o |= {"r2": float(told / whole), "r2all": float((told + sum(apart)) / whole)}
    for j in range(k): o |= judged(unit(j), f"x{j}")
    if len(weights): o |= judged(np.append(L(0), np.array(weights, L) / m.sd), "sum")
    if len(at): o |= judged(np.append(L(1), (np.array(at, L) - m.mean) / m.sd), "at")
    o |= together(list(range(k)), "all"); o["all.effect"] = o["r2"]
    if len(some): o |= together(list(some), "some")
    o["steep"] = bool(v[0] < 1e-3 * max(v))
    return o
