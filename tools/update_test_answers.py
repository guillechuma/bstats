# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.18.1", "statsmodels==0.15.0", "numpy", "pandas"]
# ///
"""Writes lib/answers_tests.blood: what SciPy and statsmodels say about small data sets.

    uv run tools/update_test_answers.py

What they don't have, such as intervals for a median difference, is worked out here by its definition,
with a list of every pair. The tests compare with the committed file and don't need Python.
"""
import json, math, multiprocessing, pathlib, random
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import mpmath, numpy as np, pandas as pd
from scipy import stats
from assumptions import apart, change, koopman, levene, shapiro
from likelihood import Trials, binomial, clumped, gamma, logistic, poisson
import bayes, survival
from mixture import mixture
from alike import solved
from categories import categories
from differences import differences, spread_out
from mixed import mixed
from scipy.optimize import brentq
from statsmodels.api import GLM, OLS, Logit, MNLogit, NegativeBinomial, add_constant, families
from statsmodels.duration.api import PHReg, SurvfuncRight, survdiff
from statsmodels.formula.api import ols
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.contingency_tables import Table, mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import FTestAnovaPower, TTestIndPower, TTestPower
from statsmodels.stats.proportion import confint_proportions_2indep, power_proportions_2indep, proportion_confint, proportions_ztest

ROOT = pathlib.Path(__file__).resolve().parent.parent
r = random.Random(4)
SIDES = {"two_sided": "two-sided", "less": "less", "greater": "greater"}


def draw(n, mean, sd, digits=None):
    xs = [r.gauss(mean, sd) for _ in range(n)]
    return [round(x, digits) for x in xs] if digits is not None else xs


def want(value, interval, p, statistic):
    low, high = (None if math.isinf(v) else float(v) for v in interval)
    return {"value": float(value), "low": low, "high": high, "p": float(p), "statistic": float(statistic)}


def ends(tail, level):
    out = 1 - level
    return {"two_sided": (out / 2, out / 2), "less": (0, out), "greater": (out, 0)}[tail]


def subset_counts(n, k):
    """Ways to choose k of 1..n by the sum above the lowest possible. Whole numbers, so exact."""
    ways = [{0: 1}] + [{} for _ in range(k)]
    for rank in range(1, n + 1):
        for j in range(min(k, rank), 0, -1):
            for s, w in ways[j - 1].items():
                ways[j][s + rank] = ways[j].get(s + rank, 0) + w
    low = k * (k + 1) // 2
    return {s - low: w for s, w in ways[k].items()}


def signed_counts(n):
    ways = {0: 1}
    for rank in range(1, n + 1):
        new = dict(ways)
        for s, w in ways.items():
            new[s + rank] = new.get(s + rank, 0) + w
        ways = new
    return ways


def left_out(counts, q):
    total, seen = sum(counts.values()), 0
    for u in sorted(counts):
        seen += counts[u]
        if Fraction(seen, total) >= Fraction(q):
            return u


def pair_interval(pairs, tail, level, below):
    pairs = sorted(pairs)
    left, right = ends(tail, level)
    return (pairs[max(below(left), 1) - 1] if left else -math.inf, pairs[-max(below(right), 1)] if right else math.inf)


def two_groups(name, a, b, tail="two_sided", level=0.95):
    out = {"name": name, "a": a, "b": b, "tail": tail, "level": level}
    side = SIDES[tail]
    for key, equal in (("welch", False), ("pooled", True)):
        t = stats.ttest_ind(a, b, equal_var=equal, alternative=side)
        out[key] = want(np.mean(a) - np.mean(b), t.confidence_interval(level), t.pvalue, t.statistic)
    n, m = len(a), len(b)
    exact = len(set(a + b)) == n + m and n < 50 and m < 50
    u = stats.mannwhitneyu(a, b, alternative=side, method="exact" if exact else "asymptotic")
    if exact:
        counts = subset_counts(n + m, n)
        below = lambda q: left_out(counts, q)
    else:
        sd = math.sqrt(n * m / 12 * (n + m + 1 - sum(t**3 - t for t in pd.Series(a + b).value_counts()) / ((n + m) * (n + m - 1))))
        below = lambda q: max(round(n * m / 2 + sd * stats.norm.ppf(q)), 0)
    pairs = [x - y for x in a for y in b]
    out["ranks"] = want(np.median(pairs), pair_interval(pairs, tail, level, below), u.pvalue, u.statistic)
    out["superiority"] = u.statistic / (n * m)
    pooled = math.sqrt(((n - 1) * np.var(a, ddof=1) + (m - 1) * np.var(b, ddof=1)) / (n + m - 2))
    unbiased = lambda df: float(mpmath.gammaprod([df / 2], [(df - 1) / 2]) / mpmath.sqrt(df / 2))
    out["hedges"] = (np.mean(a) - np.mean(b)) / pooled * unbiased(n + m - 2)
    # Delacre and others (2021), as in their package deffectsize.
    v, w = np.var(a, ddof=1), np.var(b, ddof=1)
    out["hedges_average"] = (np.mean(a) - np.mean(b)) / math.sqrt((v + w) / 2) * unbiased((n - 1) * (m - 1) * (v + w) ** 2 / ((m - 1) * v**2 + (n - 1) * w**2))
    return out


def orders_p(a, b, tail):
    """The p-value from every order of `b`, counted by which of them are used up."""
    a, b = [int(2 * v) for v in a], [int(2 * v) for v in b]
    at = {(0, 0): 1}
    for v in a:
        new = {}
        for (used, s), ways in at.items():
            for j, w in enumerate(b):
                if not used >> j & 1: new[used | 1 << j, s + v * w] = new.get((used | 1 << j, s + v * w), 0) + ways
        at = new
    seen, total = sum(v * w for v, w in zip(a, b)), math.factorial(len(a))
    below = Fraction(sum(w for (_, s), w in at.items() if s <= seen), total)
    above = Fraction(sum(w for (_, s), w in at.items() if s >= seen), total)
    return float({"less": below, "greater": above, "two_sided": min(2 * min(below, above), 1)}[tail])


def pairs(name, x, y, tail="two_sided", level=0.95):
    out = {"name": name, "x": x, "y": y, "tail": tail, "level": level}
    side = SIDES[tail]
    t = stats.ttest_rel(y, x, alternative=side)
    d = [q - p for p, q in zip(x, y)]
    out["paired"] = want(np.mean(d), t.confidence_interval(level), t.pvalue, t.statistic)
    kept = [v for v in d if v != 0]
    n = len(kept)
    exact = len({abs(v) for v in kept}) == n == len(d) and n < 50
    ranks = stats.rankdata(np.abs(kept))
    w = sum(k for k, v in zip(ranks, kept) if v > 0)
    test = stats.wilcoxon(kept, alternative=side, method="exact") if exact else stats.wilcoxon(kept, alternative=side, method="asymptotic", correction=True)
    if exact:
        counts = signed_counts(n)
        below = lambda q: left_out(counts, q)
    else:
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - sum(t**3 - t for t in pd.Series(ranks).value_counts()) / 48)
        below = lambda q: max(round(n * (n + 1) / 4 + sd * stats.norm.ppf(q)), 0)
    means = [0.5 * kept[i] + 0.5 * kept[j] for i in range(n) for j in range(i, n)]
    out["signed"] = want(np.median(means), pair_interval(means, tail, level, below), test.pvalue, w)
    c = stats.pearsonr(x, y, alternative=side)
    stat = lambda c: c * math.sqrt((n0 - 2) / (1 - c * c))
    n0 = len(x)
    out["pearson"] = want(c.statistic, c.confidence_interval(level), c.pvalue, stat(c.statistic))
    s = stats.spearmanr(x, y, alternative=side)
    left, right = ends(tail, level)
    sure = 1 - 6 / (n0**3 - n0)
    near = max(min(s.statistic, sure), -sure)
    spread = math.sqrt((1 + near**2 / 2) / (n0 - 3))
    at = lambda q: math.tanh(math.atanh(near) + spread * q)
    a, b = stats.rankdata(x), stats.rankdata(y)
    p, by = (orders_p(a, b, tail), float(sum((a - b) ** 2))) if n0 <= 12 else (s.pvalue, stat(s.statistic))
    if n0 <= 9: assert abs(p - min(1, stats.permutation_test((b,), lambda v: np.dot(a, v), permutation_type="pairings", n_resamples=np.inf, alternative=side).pvalue)) < 1e-9, name
    out["spearman"] = want(s.statistic, (at(stats.norm.ppf(left)) if left else -1, at(stats.norm.isf(right)) if right else 1), p, by)
    fit = OLS(y, add_constant(x)).fit()
    line = stats.linregress(x, y)
    out["line"] = [fit.params[1], fit.params[0], math.sqrt(fit.scale), fit.rsquared, fit.bse[1], line.pvalue, *fit.conf_int(1 - level)[1]]
    at = x[0] + 1.5
    f = fit.get_prediction([[1, at]]).summary_frame(alpha=1 - level).iloc[0]
    out["at"] = [at, f["mean"], f["mean_ci_lower"], f["mean_ci_upper"], f["obs_ci_lower"], f["obs_ci_upper"]]
    return out


def summary(name, xs):
    s = pd.Series(xs)
    q = [float(v) for v in np.quantile(xs, [0, 0.1, 0.25, 0.5, 0.75, 0.99, 1])]
    return {"name": name, "xs": xs, "numbers": [s.mean(), s.var(), s.sem(), s.skew(), s.kurt(), float(stats.median_abs_deviation(xs))], "quantiles": q, "ranks": [float(v) for v in stats.rankdata(xs)]}


def share(hits, n, against, tail):
    test = stats.binomtest(hits, n, against, alternative=SIDES[tail])
    ci = test.proportion_ci(0.95, method="wilson")
    return {"hits": hits, "n": n, "against": against, "tail": tail, "want": want(hits / n, ci, test.pvalue, hits)}


def shares(h1, n1, h2, n2):
    z, p = proportions_ztest([h1, h2], [n1, n2])
    ci = confint_proportions_2indep(h1, n1, h2, n2, method="newcomb")
    return {"hits": [h1, h2], "n": [n1, n2], "want": want(h1 / n1 - h2 / n2, ci, p, z), "ratio": want(h1 / n1 / (h2 / n2), koopman(h1, n1, h2, n2, "two_sided", 0.95).values(), p, z)}


def exact_f(groups, equal):
    """F and its second degrees of freedom in whole-number fractions, because SciPy loses digits far from zero."""
    groups = [[Fraction(x) for x in g] for g in groups]
    k, n = len(groups), sum(map(len, groups))
    means = [sum(g) / len(g) for g in groups]
    squares = [sum((x - m) ** 2 for x in g) for g, m in zip(groups, means)]
    if equal:
        middle = sum(map(sum, groups)) / n
        return sum(len(g) * (m - middle) ** 2 for g, m in zip(groups, means)) / (k - 1) / (sum(squares) / (n - k)), n - k
    w = [len(g) * (len(g) - 1) / s for g, s in zip(groups, squares)]
    middle = sum(v * m for v, m in zip(w, means)) / sum(w)
    unsure = sum((1 - v / sum(w)) ** 2 / (len(g) - 1) for v, g in zip(w, groups))
    between = sum(v * (m - middle) ** 2 for v, m in zip(w, means)) / (k - 1)
    return between / (1 + Fraction(2 * (k - 2), k * k - 1) * unsure), (k * k - 1) / (3 * unsure)


def two_way(name, rows, weights):
    """The matrix formulas in exact fractions, checked against statsmodels's type III table. Welch and James's test
    has no Python package, and tools/verify compares it with R's welchADF."""
    a, b, flat = len(rows), len(rows[0]), [g for row in rows for g in row]
    exact = [[Fraction(v) for v in g] for g in flat]
    n, means = [len(g) for g in flat], [sum(g) / len(g) for g in exact]
    variances = [sum((v - m) ** 2 for v in g) / (len(g) - 1) for g, m in zip(exact, means)]
    N, k = sum(n), a * b
    spread = sum(v * (c - 1) for v, c in zip(variances, n)) / (N - k)

    def solve(m, right):
        m = [row[:] + r[:] for row, r in zip(m, right)]
        for i in range(len(m)):
            p = next(j for j in range(i, len(m)) if m[j][i]); m[i], m[p] = m[p], m[i]
            m[i] = [x / m[i][i] for x in m[i]]
            for j in range(len(m)):
                if j != i: m[j] = [x - m[j][i] * y for x, y in zip(m[j], m[i])]
        return [row[len(m):] for row in m]

    def test(C, errors, df2):
        cm = [[sum(c * m for c, m in zip(row, means))] for row in C]
        inside = [[sum(p * q * e for p, q, e in zip(r, s, errors)) for s in C] for r in C]
        f, q = sum(x[0] * y[0] for x, y in zip(cm, solve(inside, cm))), len(C)
        if df2 is None:
            back = solve(inside, C)
            u = sum((errors[i] * sum(C[r][i] * back[r][i] for r in range(q))) ** 2 / (n[i] - 1) for i in range(k))
            f, df2 = f / (q + 2 * u - 6 * u / (q + 2)), Fraction(q * (q + 2)) / (3 * u)
        else: f = f / q
        above = q * (f - 1)
        return [float(f), float(stats.f.sf(float(f), q, float(df2))), q, float(df2), max(float(above / (above + N)), 0.0)]

    e = lambda at, i: (at == i) - (at == 0)
    Cs = [[[e(x // b, i) for x in range(k)] for i in range(1, a)], [[e(x % b, j) for x in range(k)] for j in range(1, b)],
          [[e(x // b, i) * e(x % b, j) for x in range(k)] for i in range(1, a) for j in range(1, b)]]
    out = {"name": name, "groups": rows, "weights": weights}
    out["welch"] = [test(C, [v / c for v, c in zip(variances, n)], None) for C in Cs]
    out["pooled"] = [test(C, [spread / c for c in n], N - k) for C in Cs]
    frame = pd.DataFrame([(v, str(i), str(j)) for i, row in enumerate(rows) for j, g in enumerate(row) for v in g], columns=["y", "p", "q"])
    table = anova_lm(ols("y ~ C(p, Sum) * C(q, Sum)", frame).fit(), typ=3)
    for got, (f, p) in zip(out["pooled"], table[["F", "PR(>F)"]].values[1:4]): assert abs(got[0] - f) <= 1e-6 * f and abs(got[1] - p) <= 1e-6 * p + 1e-12, (name, got, f, p)
    w = [Fraction(x) for x in weights]
    value = float(sum(x * m for x, m in zip(w, means)))
    for key, errors, df in (("contrast", variances, None), ("pooled_contrast", [spread] * k, N - k)):
        parts = [x * x * v / c for x, v, c in zip(w, errors, n)]
        df = float(df or sum(parts) ** 2 / sum(p * p / (c - 1) for p, c in zip(parts, n)))
        error = float(sum(parts)) ** 0.5
        reach, t = stats.t.ppf(0.975, df) * error, value / error
        out[key] = {"value": value, "low": value - reach, "high": value + reach, "p": 2 * stats.t.sf(abs(t), df), "statistic": t}
    return out


def several(name, *groups):
    n, out = sum(map(len, groups)), {"name": name, "groups": groups}
    k = len(groups)
    for key, equal in (("welch", False), ("pooled", True)):
        t = stats.f_oneway(*groups, equal_var=equal)
        f, df2 = map(float, exact_f(groups, equal))
        p = stats.f.sf(f, k - 1, df2)
        assert abs(t.statistic - f) <= 1e-8 * f and abs(t.pvalue - p) <= 1e-7 * p, "disagrees with SciPy"
        above = (k - 1) * (f - 1)
        out[key] = [f, p, k - 1, df2, max(above / (above + n), 0)]
    h = stats.kruskal(*groups)
    out["ranks"] = [h.statistic, h.pvalue, k - 1, h.statistic / (n - 1)]
    f, p, effect = levene(groups)
    t = stats.levene(*groups, center="median")
    assert abs(t.statistic - f) <= 1e-9 * f and abs(t.pvalue - p) <= 1e-9 * p, "disagrees with SciPy"
    out["spread"] = [f, p, k - 1, n - k, effect]
    return out


def table(name, counts):
    t = stats.chi2_contingency(counts, correction=False)
    return {"name": name, "counts": counts, "chi": [t.statistic, t.pvalue, t.dof, stats.contingency.association(counts, method="cramer")],
            "expected": t.expected_freq.tolist(), "residuals": Table(np.array(counts), shift_zeros=False).standardized_resids.tolist()}


def kinds(name, counts, parts):
    whole = [sum(counts) * p / math.fsum(parts) for p in parts]
    t = stats.chisquare(counts, whole)
    return {"name": name, "counts": counts, "parts": parts, "chi": [t.statistic, t.pvalue, len(counts) - 1, math.sqrt(t.statistic / sum(counts))], "expected": whole,
            "residuals": [(c - e) / math.sqrt(e * (1 - p / math.fsum(parts))) for c, e, p in zip(counts, whole, parts)]}


def fisher(a, b, c, d, tail="two_sided", level=0.95):
    """The odds ratio and its ends by their definition, with 40 digits. SciPy's search stops earlier."""
    mpmath.mp.dps = 40
    low, high = max(0, a - d), min(a + b, a + c)
    ways = {k: math.comb(a + b, k) * math.comb(c + d, a + c - k) for k in range(low, high + 1)}

    def average(r, score):
        each = {k: w * mpmath.e ** (r * (k - low)) for k, w in ways.items()}
        return sum(w * score(k) for k, w in each.items()) / sum(each.values())

    def solve(f):
        x, y = mpmath.mpf(-60), mpmath.mpf(60)
        for _ in range(100):
            mid = (x + y) / 2
            x, y = (mid, y) if f(mid) < 0 else (x, mid)
        return float(mpmath.e**x)

    left, right = ends(tail, level)
    lower = solve(lambda r: average(r, lambda k: k >= a) - left) if left and a > low else 0
    upper = solve(lambda r: right - average(r, lambda k: k <= a)) if right and a < high else math.inf
    value = 0 if a == low else solve(lambda r: average(r, lambda k: k) - a)
    p = stats.fisher_exact([[a, b], [c, d]], alternative=SIDES[tail]).pvalue
    near = stats.contingency.odds_ratio([[a, b], [c, d]])
    assert abs(near.statistic - value) <= 1e-6 * value, "disagrees with SciPy"
    return {"cells": [a, b, c, d], "tail": tail, "level": level, "want": want(value, (lower, upper), p, a)}


def marked(m, o, n, k):
    """Exact, from whole numbers."""
    ways = lambda i: math.comb(m, i) * math.comb(o, n - i) if 0 <= i <= m and 0 <= n - i <= o else 0
    total = math.comb(m + o, n)
    return {"of": [m, o, n, k], "want": [float(Fraction(v, total)) for v in (ways(k), sum(map(ways, range(k + 1))), sum(map(ways, range(k + 1, n + 1))))]}


def repeated(name, *times):
    """Everything up to p in whole-number fractions. The correction is by its definition, from the covariances."""
    k, n = len(times), len(times[0])
    x = [[Fraction(v) for v in t] for t in times]
    rows, columns = [sum(t[i] for t in x) / k for i in range(n)], [sum(t) / n for t in x]
    middle = sum(columns) / k
    between = n * sum((c - middle) ** 2 for c in columns)
    left = sum((x[j][i] - rows[i] - columns[j] + middle) ** 2 for j in range(k) for i in range(n))
    cov = [[sum((a - ma) * (b - mb) for a, b in zip(s, t)) / (n - 1) for t, mb in zip(x, columns)] for s, ma in zip(x, columns)]
    side, whole = [sum(row) / k for row in cov], sum(map(sum, cov)) / k**2
    center = [[cov[a][b] - side[a] - side[b] + whole for b in range(k)] for a in range(k)]
    even = sum(center[j][j] for j in range(k)) ** 2 / ((k - 1) * sum(v * v for row in center for v in row))
    f, df, df2 = float(between / left * (n - 1)), float((k - 1) * even), float((k - 1) * (n - 1) * even)
    h = stats.friedmanchisquare(*times)
    return {"name": name, "times": times, "anova": [f, stats.f.sf(f, df, df2), df, df2, float(between / (between + left))], "ranks": [h.statistic, h.pvalue, k - 1, h.statistic / (n * (k - 1))]}


def shifted_t_above(df, shift, limit):
    """By its definition: over every spread a sample can have."""
    density = lambda s: 2 * mpmath.exp(df / 2 * mpmath.log(df / 2) - mpmath.loggamma(df / 2) + (df - 1) * mpmath.log(s) - df * s * s / 2)
    wide = 12 / mpmath.sqrt(2 * df)
    marks = [mpmath.mpf(0)] + [v for v in (1 - wide, 1 - wide / 3, mpmath.mpf(1), 1 + wide / 3, 1 + wide, 1 + 3 * wide) if v > 0]
    return mpmath.quad(lambda s: density(s) * mpmath.ncdf(shift - limit * s) if s else 0, marks)


def limit_t(df, out):
    start = stats.t.isf(float(out), float(df))
    return mpmath.findroot(lambda t: mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True) / 2 - out, start)


def power(kind, *of, tail="two_sided", level=0.95):
    mpmath.mp.dps = 30
    left, right = (mpmath.mpf(v) for v in ends(tail, level))
    side = {"two_sided": "two-sided", "less": "smaller", "greater": "larger"}[tail]
    if kind in ("mean", "means"):
        effect, n = mpmath.mpf(of[0]), of[1:]
        df = mpmath.mpf(sum(n) - len(n))
        shift = effect / mpmath.sqrt(sum(mpmath.mpf(1) / v for v in n))
        value = sum(shifted_t_above(df, s, limit_t(df, out)) for s, out in ((shift, left), (-shift, right)) if out)
        near = TTestPower().power(of[0], n[0], 1 - level, alternative=side) if kind == "mean" else TTestIndPower().power(of[0], n[0], 1 - level, n[1] / n[0], alternative=side)
    elif kind == "groups":
        sd, n, means = of[0], of[1], [mpmath.mpf(v) for v in of[2:]]
        k = len(means)
        a, b, out = mpmath.mpf(k - 1), mpmath.mpf(k * (n - 1)), 1 - mpmath.mpf(level)
        effect = sum((v - sum(means) / k) ** 2 for v in means) / mpmath.mpf(sd) ** 2
        above = lambda x, more: mpmath.betainc(b / 2, a / 2 + more, 0, b / (b + a * x), regularized=True)
        limit = mpmath.findroot(lambda x: above(x, 0) - out, stats.f.isf(1 - level, k - 1, k * (n - 1)))
        half = effect * n / 2
        value = mpmath.nsum(lambda j: mpmath.exp(-half) * half**j / mpmath.factorial(j) * above(limit, j), [0, 200], method="d")
        near = FTestAnovaPower().power(float(mpmath.sqrt(effect / k)), n * k, 1 - level, k)
    else:
        z = lambda out: mpmath.sqrt(2) * mpmath.erfinv(1 - 2 * out)
        if kind == "proportions":
            (a, b), (na, nb) = map(mpmath.mpf, of[:2]), of[2:]
            whole = (a * na + b * nb) / (na + nb)
            assumed, real = mpmath.sqrt(whole * (1 - whole) * (mpmath.mpf(1) / na + mpmath.mpf(1) / nb)), mpmath.sqrt(a * (1 - a) / na + b * (1 - b) / nb)
            shift = a - b
            near = power_proportions_2indep(of[0] - of[1], of[1], na, nb / na, 1 - level, alternative=side, return_results=False)
        else:
            assumed, real, shift, near = 1, 1, mpmath.atanh(of[0]) * mpmath.sqrt(of[1] - 3), None
        value = sum(mpmath.ncdf((s - z(out) * assumed) / real) for s, out in ((shift, left), (-shift, right)) if out)
    assert near is None or abs(near - value) <= 1e-6 * value, f"disagrees with statsmodels: {kind} {of} {near} {value}"
    return {"kind": kind, "of": [float(v) for v in of], "tail": tail, "level": level, "power": float(value)}


def drift(n, *means):
    """Subjects with their own level, and noise that carries over from one time to the next."""
    out = [[] for _ in means]
    for _ in range(n):
        own, noise = r.gauss(0, 3), 0
        for t, mean in zip(out, means):
            noise = 0.7 * noise + r.gauss(0, 1)
            t.append(mean + own + noise)
    return out


ps = [0.01, 0.04, 0.03, 0.005, 0.6, 0.03, 0.0002]
x30 = draw(30, 50, 8)
data = {
    "summaries": [summary("small", [3.5, 1.0, 2.0, 2.0, 9.0]), summary("far from zero", [1e9 + v for v in (4, 7, 13, 16, 16, 21)]), summary("many", draw(200, 2, 3, 2))],
    "groups": [
        two_groups("small", draw(6, 5, 1), draw(5, 7, 1.5)),
        two_groups("uneven", draw(40, 5, 1), draw(12, 5.5, 4)),
        two_groups("less", draw(9, 5, 1), draw(11, 6, 1), "less", 0.9),
        two_groups("greater", draw(20, 5, 1), draw(20, 4.5, 1), "greater", 0.99),
        two_groups("ties", draw(25, 5, 2, 0), draw(30, 6, 2, 0)),
        two_groups("ties less", draw(25, 5, 2, 0), draw(30, 6, 2, 0), "less"),
        two_groups("large", draw(80, 100, 15), draw(60, 108, 15)),
        two_groups("far apart", draw(60, 0, 1), draw(55, 30, 1)),
    ],
    "pairs": [
        pairs("small", x := draw(8, 10, 2), [v + r.gauss(0.8, 1) for v in x]),
        pairs("few ties", [1, 2, 2, 4, 5, 7, 7, 8.5], [2, 1, 3, 3, 6, 5, 9, 9]),
        pairs("few ties less", [1, 2, 2, 4, 5, 7, 7, 8], [6, 9, 5, 5, 3, 4, 1, 2], "less"),
        pairs("twelve", [3, 1, 4, 1.5, 9, 2.6, 5, 3.5, 8, 9.7, 9.3, 2.3], [2, 7, 1, 8, 2.8, 1.8, 2.8, 4, 5, 9, 0.4, 5.2], "greater", 0.9),
        pairs("line", x30, [2 + 0.7 * v + r.gauss(0, 4) for v in x30]),
        pairs("falling", x30, [90 - 0.9 * v + r.gauss(0, 9) for v in x30], "less", 0.9),
        pairs("ties", x := draw(60, 5, 2, 0), [v + round(r.gauss(0.4, 1)) for v in x]),
        pairs("ties greater", x, [v + round(r.gauss(0.4, 1)) for v in x], "greater"),
    ],
    "shares": [share(h, n, p, t) for h, n, p, t in ((7, 10, 0.5, "two_sided"), (0, 12, 0.2, "two_sided"), (3, 15, 0.1, "greater"), (40, 200, 0.27, "less"), (560, 1000, 0.5, "two_sided"), (12, 12, 0.9, "two_sided"), (2, 40, 0.15, "two_sided"))],
    "two_shares": [shares(30, 100, 45, 110), shares(1, 20, 9, 22), shares(0, 15, 5, 15), shares(36, 40, 16, 80)],
    "several": [
        several("three", draw(8, 5, 1), draw(12, 6, 2), draw(10, 7, 1)),
        several("two", draw(9, 5, 1), draw(14, 6, 3)),
        several("alike", draw(20, 5, 1), draw(20, 5, 1), draw(20, 5, 1), draw(20, 5, 1)),
        several("ties", draw(15, 5, 2, 0), draw(25, 6, 2, 0), draw(20, 8, 3, 0)),
        several("large and far", [1e6 + v for v in draw(30, 0, 1)], [1e6 + v for v in draw(40, 3, 1)], [1e6 + v for v in draw(50, 9, 2)]),
    ],
    "tables": [table("2 by 2", [[12, 5], [9, 20]]), table("3 by 4", [[30, 12, 8, 5], [10, 25, 9, 6], [7, 11, 30, 14]]), table("no relation", [[10, 20], [20, 40]]), table("strong", [[400, 10], [15, 380]])],
    "kinds": [kinds("jurors", [205, 26, 25, 19], [0.72, 0.07, 0.12, 0.09]), kinds("Mendel", [315, 108, 101, 32], [9, 3, 3, 1]), kinds("one is never there", [12, 0, 30], [0.25, 0.05, 0.7]), kinds("far off", [5, 900], [0.5, 0.5])],
    "apart": [{"counts": [a, n, b, k], "against": d, "tail": t, "want": apart(a, n, b, k, d, t)} for a, n, b, k, d, t in ((958, 1000, 899, 1000, 0.03, "greater"), (958, 1000, 899, 1000, 0.03, "two_sided"), (30, 100, 45, 110, -0.1, "two_sided"), (0, 15, 5, 15, -0.2, "less"), (20, 20, 18, 22, 0.05, "two_sided"), (0, 30, 0, 40, 0.1, "less"))],
    "fisher": [fisher(8, 2, 1, 5), fisher(3, 1, 1, 3), fisher(0, 10, 6, 9), fisher(40, 60, 25, 80, "greater", 0.9), fisher(12, 30, 20, 15, "less"), fisher(300, 200, 260, 270)],
    "marked": [marked(10, 6, 9, 8), marked(50, 500, 60, 20), marked(1000, 3000, 400, 100), marked(3, 3, 5, 2)],
    "repeated": [
        repeated("four times", *drift(14, 5, 5.5, 6, 7)),
        repeated("no change", *drift(9, 5, 5, 5)),
        repeated("more times than subjects", *drift(4, 1, 2, 3, 3, 4, 5)),
        repeated("ties", *[[float(round(v)) for v in t] for t in drift(20, 3, 3, 4)]),
        repeated("large and far", *[[1e6 + v for v in t] for t in drift(30, 0, 1, 4)]),
    ],
    "powers": [
        power("means", 0.5, 64, 64), power("means", 0.5, 20, 50, tail="greater"), power("means", 0.3, 15, 15, tail="less"), power("means", -1.2, 4, 7, level=0.99), power("means", 0.05, 4000, 4000),
        power("mean", 0.4, 30), power("mean", 2.5, 3), power("mean", 0.2, 200, tail="greater", level=0.9), power("mean", 0.5, 2, level=0.999999),
        power("groups", 4, 12, 10, 12, 15), power("groups", 1, 5, 0, 0, 0, 1), power("groups", 10, 60, 1, 3, 5, 7, 9),
        power("proportions", 0.2, 0.3, 200, 200), power("proportions", 0.6, 0.5, 80, 120, tail="greater"), power("proportions", 0.01, 0.03, 1000, 1000, level=0.99),
        power("correlation", 0.3, 85), power("correlation", -0.5, 20, tail="less"), power("correlation", 0.1, 50, level=0.9),
    ],
    "ps": ps,
    "adjusted": [[float(v) for v in multipletests(ps, method=k)[1]] for k in ("bonferroni", "holm", "fdr_bh")],
}


def regression(name, columns, y, level=0.95):
    """For each column value, error, p, low and high. Then the whole, the last two columns together, and a prediction."""
    fit = OLS(y, add_constant(np.array(columns).T)).fit()
    k = len(columns)
    ends = fit.conf_int(1 - level)
    at = [c[0] + 0.5 for c in columns]
    f = fit.get_prediction([[1, *at]]).summary_frame(alpha=1 - level).iloc[0]
    some = fit.f_test(np.eye(k + 1)[-2:])
    return {
        "name": name, "columns": columns, "y": y, "level": level,
        "each": [[fit.params[i], fit.bse[i], fit.pvalues[i], *ends[i]] for i in range(1, k + 1)],
        "whole": [fit.params[0], math.sqrt(fit.scale), fit.rsquared, fit.rsquared_adj, fit.fvalue, fit.f_pvalue],
        "some": [some.fvalue, some.pvalue], "at": [f["mean"], f["mean_ci_lower"], f["mean_ci_upper"], f["obs_ci_lower"], f["obs_ci_upper"]],
    }


def predictors(n):
    age, group = draw(n, 40, 12, 1), [r.randrange(3) for _ in range(n)]
    dose = [round(a / 10 + r.gauss(0, 1), 2) for a in age]
    y = [round(5 + 0.2 * a - 0.8 * d + 2 * (g == 1) + r.gauss(0, 2), 2) for a, d, g in zip(age, dose, group)]
    return [age, dose, [float(g == 1) for g in group], [float(g == 2) for g in group]], y


data["regressions"] = [regression("a category and two numbers", *predictors(40)), regression("few rows", *predictors(9), level=0.9), regression("two numbers", *(lambda x, y: (x[:2], y))(*predictors(25)), level=0.99)]
data["two_ways"] = [
    two_way("2 by 2", [[draw(8, 5, 1), draw(9, 6, 2)], [draw(12, 5, 1.5), draw(7, 8, 1)]], [1.0, -1.0, -1.0, 1.0]),
    two_way("2 by 3", [[draw(10, 5, 1), draw(6, 6, 2), draw(15, 7, 1)], [draw(10, 5, 1), draw(10, 6, 3), draw(4, 7, 1)]], [1.0, 1.0, -2.0, 0.0, 0.0, 0.0]),
    two_way("4 by 3 and even", [[draw(5, i + j, 1 + j) for j in range(3)] for i in range(4)], [1.0] * 6 + [-1.0] * 6),
    two_way("large and far", [[[1e6 + v for v in draw(20 + 9 * i, 3 * i * j, 1 + i)] for j in range(2)] for i in range(3)], [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]),
]


def in_chances(name, columns, ys, level, ordered=None, fit=None):
    """For each category: the average chance if all rows had the highest value of the first predictor, that with the lowest, and the difference with its error and
    interval. `fit` gives the chances of all rows by a model of another library."""
    these, those = spread_out(columns)
    w = differences(columns, ys, these, those, level, ordered)
    names = [""] if ordered is None else [str(k) for k in range(max(ys) + 1)]
    if fit: assert np.allclose(np.atleast_1d(np.mean(fit(these), 0) - np.mean(fit(those), 0)), [w[f"{k}.value"] for k in names], rtol=1e-5, atol=1e-6), name
    return [[w[f"{k}.{e}"] for e in ("these", "those", "value", "error", "low", "high")] for k in names]


def yes_or_no(name, columns, effects, tail="two_sided", level=0.95, ys=None):
    """For each column the odds ratio, p, statistic, low and high. Then the whole, the last two together, and a chance."""
    middle = [sum(c) / len(c) for c in columns]
    ys = ys or [int(r.random() < 1 / (1 + math.exp(-sum(e * (v - m) for e, v, m in zip(effects, row, middle))))) for row in zip(*columns)]
    k, q = len(columns), [m + 0.5 for m in middle]
    w = logistic(columns, ys, level, tail, q, [k - 2, k - 1])
    fit = Logit(ys, add_constant((np.array(columns).T - middle))).fit(disp=0, method="newton", tol=1e-14)
    assert np.allclose(fit.params[1:], [w[f"x{j}.log"] for j in range(k)], rtol=1e-9) and abs(fit.llf - w["log"]) < 1e-9, name
    return {"name": name, "columns": columns, "ys": [v == 1 for v in ys], "tail": tail, "level": level, "q": q,
            "each": [{"value": w[f"x{j}.value"], "p": w[f"x{j}.p"], "statistic": w[f"x{j}.stat"], "low": w[f"x{j}.low"], "high": None if math.isinf(w[f"x{j}.high"]) else w[f"x{j}.high"]} for j in range(k)],
            "whole": [w["intercept"], w["r2"], w["log"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]], "at": [w["at.value"], w["at.low"], w["at.high"]],
            "apart": in_chances(name, columns, ys, level, fit=lambda c: fit.predict(add_constant(np.array(c).T - middle, has_constant="add")))}


data["logistics"] = [
    yes_or_no("two numbers", [draw(40, 0, 1), draw(40, 50, 9)], [1, -0.05]),
    yes_or_no("a category and a number", [draw(90, 20, 4), *(lambda g: [[float(v == 1) for v in g], [float(v == 2) for v in g]])([r.randrange(3) for _ in range(90)])], [0.1, 1, -1], "greater", 0.9),
    yes_or_no("whole numbers", [draw(60, 5, 2, 0), draw(60, 3, 2, 0)], [0.3, 0.2], "less"),
    yes_or_no("far", [[1e5 + v for v in draw(70, 0, 1)], draw(70, 0, 1)], [0.7, 0.1], "two_sided", 0.99),
    # Most rows look certain well before the lower end, where the likelihood has a corner.
    yes_or_no("a corner", [[-4.0, 0.0, -0.04, -0.4, -4.0, -4.0, -400.0, -4.0, -4.0, -40.0], [-4.0, -2.0, -4.0, -3.0] + [-4.0] * 6], [], ys=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
    yes_or_no("a high level", [[-8.0, -8.0, 1.0, -1.0, -8.0, -8.0, 1.0, 1.0, -8.0], [-4.0, -4.0, -3.0, -2.0] + [-4.0] * 5], [], "two_sided", 0.999999, [0, 0, 0, 1, 0, 0, 1, 1, 0]),
    # The difference in chances is all but flat at one end, and another is further.
    yes_or_no("a flat end", [[0.03, -0.63, -0.29, 0.16, -5.67, 2.26, 0.87, 0.43, -0.16, 25.02, 0.17, 0.2, 0.6, 0.59, -0.07, 4.3, -4.8, 0.95, 20.25, -1.06, 1.89, -0.15, 0.01, 12.41, -0.55, -7.26, -1.54, -2.58, -0.43, 0.64], [0.34, -0.62, -16.23, 0.55, -0.02, 0.97, -0.3, -0.62, -0.74, 2.25, -0.94, -0.74, 0.29, 0.04, 0.87, 3.14, 0.82, 1.45, -0.48, 2.77, 1.34, -0.96, 0.24, -0.71, -1.97, -1.61, 4.79, 0.57, 0.38, 7.09]], [], ys=[0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
    # Newton's method jumps to and fro when it looks for the ends of these.
    yes_or_no("to and fro", [[-0.433, -0.308, 1.007, 2.493, 0.27, 3.2, -0.936, -0.001, 0.258, 0.49, -1.418, 18.04], [2.63, 0.828, -0.364, 5.33, -0.602, -0.736, -1.03, -1.852, -0.396, 12.91, 0.168, 0.315]], [], ys=[1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1]),
    yes_or_no("to and fro with a product", (lambda a, b: [b, a, [u * v for u, v in zip(a, b)]])([0.0, 0.017062, -0.005352, 0.0, 0.0, 0.008244, -0.004872, 0.001499, 0.020835, -0.0, 0.015201, -0.010807, 0.009527, -0.016643, 0.0, 0.0, -0.0, -0.0], [5.0, 2.0, 1.0, 1.0, 40.0, 40.0, 1.0, 0.0, 1.0, 5.0, 40.0, 40.0, 5.0, 5.0, 1.0, 2.0, 5.0, 5.0]), [], ys=[0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1]),
]


def shape(name, xs):
    w, p = shapiro(xs)
    t = stats.shapiro(xs)
    assert abs(t.statistic - w) < 1e-6 and abs(t.pvalue - p) < 1e-4, "disagrees with SciPy"
    return {"name": name, "xs": xs, "w": w, "p": p}


def changed(gained, lost, n, tail="two_sided", level=0.95):
    w = change(gained, lost, n, tail, level)
    if tail == "two_sided" and gained != lost: assert abs(mcnemar([[n - gained - lost, gained], [lost, 0]], exact=True).pvalue - stats.binom.pmf(gained, gained + lost, 0.5) - w["p"]) < 1e-9
    return {"counts": [gained, lost, n], "tail": tail, "level": level, "want": {**w, "statistic": gained}}


data["shapes"] = [
    shape("three values", [1.0, 2.5, 7.0]),
    shape("three with a tie", [1.0, 1.0, 7.0]),
    shape("four", draw(4, 0, 1)),
    shape("five", draw(5, 0, 1)),
    shape("six", draw(6, 0, 1)),
    shape("eleven", draw(11, 0, 1)),
    shape("twelve", draw(12, 0, 1)),
    shape("rounded", draw(40, 5, 2, 0)),
    shape("long tail", [round(math.exp(v), 3) for v in draw(60, 0, 1)]),
    shape("far from zero", [1e6 + v for v in draw(80, 0, 1, 2)]),
    shape("many", draw(300, 10, 3, 2)),
]
data["changes"] = [
    changed(12, 3, 80), changed(3, 12, 80, "less", 0.9), changed(12, 3, 80, "greater", 0.99), changed(0, 0, 25), changed(6, 0, 6),
    changed(0, 7, 30), changed(5, 5, 11), changed(150, 86, 1600), changed(60, 20, 90, "less"), changed(900, 1000, 100000),
]


def of(w, name): return {"value": w[f"{name}.value"], "p": w[f"{name}.p"], "statistic": w[f"{name}.stat"], **{end: None if w[f"{name}.{end}"] is None or math.isinf(w[f"{name}.{end}"]) else w[f"{name}.{end}"] for end in ("low", "high")}}


def counted(name, columns, effects, rate, clumps=1.0, exposure=None, spread="measured", tail="two_sided", level=0.95, events=None):
    """As `yes_or_no`, for counts that vary `clumps` times as much as independent events."""
    middle, times = [sum(c) / len(c) for c in columns], exposure or [1.0] * len(columns[0])
    rand = np.random.default_rng(len(name))
    means = [rate * t * math.exp(sum(e * (v - m) for e, v, m in zip(effects, row, middle))) for t, row in zip(times, zip(*columns))]
    events = events or [int(rand.poisson(m) if clumps == 1 else rand.negative_binomial(m / (clumps - 1), 1 / clumps)) for m in means]
    k, q = len(columns), [m + 0.5 for m in middle]
    weights = [1.0] + [-0.5] * (k - 1)
    w = poisson(columns, events, times, spread == "measured", level, tail, q, [k - 2, k - 1], weights)
    fit = GLM(events, add_constant(np.array(columns).T - middle), family=families.Poisson(), exposure=times).fit(tol=1e-14, scale="X2" if spread == "measured" else None)
    assert np.allclose(fit.params[1:], [w[f"x{j}.log"] for j in range(k)], rtol=1e-8) and abs(fit.pearson_chi2 / fit.df_resid / w["dispersion"] - 1) < 1e-8, name
    assert abs(1 - fit.deviance / fit.null_deviance - w["r2"]) < 1e-8 and abs(families.Poisson().loglike(np.array(events), fit.mu) - w["log"]) < 1e-7, name
    return {"name": name, "columns": columns, "counts": events, "exposure": exposure or [], "spread": spread, "tail": tail, "level": level, "q": q, "weights": weights,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"),
            "whole": [w["intercept"], w["r2"], w["dispersion"], w["log"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]], "at": [w["at.value"], w["at.low"], w["at.high"]]}


def three_groups(n): return (lambda g: [[float(v == 1) for v in g], [float(v == 2) for v in g]])([r.randrange(3) for _ in range(n)])


data["counted"] = [
    counted("events in some time", [draw(40, 60, 8), draw(40, 0, 1)], [0.05, 0.3], 0.4, 2.5, draw(40, 12, 2, 1)),
    counted("a category and a number", [draw(70, 20, 4), *three_groups(70)], [0.1, 0.5, -0.7], 3, 1.5, tail="greater", level=0.9),
    counted("independent events", [draw(50, 5, 2, 0), draw(50, 3, 2, 0)], [0.1, 0.2], 1.2, spread="poisson", tail="less"),
    counted("large counts", [draw(30, 0, 1), draw(30, 1e5, 10)], [0.2, 0.01], 3e5, 400.0, level=0.99),
    counted("mostly none", [draw(60, 0, 1), draw(60, 0, 1)], [0.8, 0.2], 0.2, spread="poisson"),
    counted("few rows", [[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 1.0, 4.0, 3.0, 9.0]], [], 1, events=[2, 1, 6, 9, 11], level=0.8),
]


def in_clumps(name, columns, effects, rate, clumping, exposure=None, tail="two_sided", level=0.95, events=None):
    """As `counted`, for rates that differ between rows that are alike."""
    middle, times = [sum(c) / len(c) for c in columns], exposure or [1.0] * len(columns[0])
    rand = np.random.default_rng(len(name))
    means = [rate * t * math.exp(sum(e * (v - m) for e, v, m in zip(effects, row, middle))) for t, row in zip(times, zip(*columns))]
    events = events or [int(rand.poisson(m * (rand.gamma(1 / clumping, clumping) if clumping else 1))) for m in means]
    k, q = len(columns), [m + 0.5 for m in middle]
    weights = [1.0] + [-0.5] * (k - 1)
    some = [k - 2, k - 1] if k > 1 else [0]
    w = clumped(columns, events, times, level, tail, q, some, weights)
    if w["clumping"]:
        # At a top the slopes are 0. Its own search can run away from there.
        model = NegativeBinomial(events, add_constant(np.array(columns).T - middle), exposure=times)
        top = np.array([w["intercept"] + sum(w[f"x{j}.log"] * m for j, m in enumerate(middle)), *[w[f"x{j}.log"] for j in range(k)], w["clumping"]])
        model._transparams = False  # The clumping as it is, and not its log.
        assert abs(model.loglike(top) - w["log"]) < 1e-7 * max(1, abs(w["log"])), name
        assert all(abs(model.score(top)) < 1e-5 * np.sqrt(np.diag(-model.hessian(top)))), name
    return {"name": name, "columns": columns, "counts": events, "exposure": exposure or [], "tail": tail, "level": level, "q": q, "weights": weights, "together": some,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"),
            "whole": [w["intercept"], w["r2"], w["dispersion"], w["log"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"], w["clumping"]], "at": [w["at.value"], w["at.low"], w["at.high"]]}


def summed(name, kind, a, b, others, ys, weights, level=0.95, tail="two_sided"):
    """A weighted sum of the coefficients of a, b, their products and any others: the change with `a` at some value of `b`."""
    columns = [*a, *b, *[[u * v for u, v in zip(x, z)] for x in a for z in b], *others]
    k, both = len(columns), list(range(len(a) + len(b), len(a) + len(b) + len(a) * len(b)))
    if kind == "logistic":
        w = logistic(columns, ys, level, tail, [0.0] * k, both, weights)
        found, some = of(w, "sum"), [w["some.stat"], w["some.p"]]
    else:
        fit = OLS(ys, add_constant(np.array(columns).T)).fit()
        t = fit.t_test([0, *weights])
        left, right = ends(tail, level)
        value, error = t.effect.item(), t.sd.item()
        found = want(value, [value - error * stats.t.isf(left, fit.df_resid) if left else -math.inf, value + error * stats.t.isf(right, fit.df_resid) if right else math.inf],
                     {"two_sided": 2 * stats.t.sf(abs(value / error), fit.df_resid), "less": stats.t.cdf(value / error, fit.df_resid), "greater": stats.t.sf(value / error, fit.df_resid)}[tail], value / error)
        f = fit.f_test(np.eye(k + 1)[[i + 1 for i in both]])
        some = [f.fvalue, f.pvalue]
    return {"name": name, "kind": kind, "a": a, "b": b, "others": others, "ys": ys, "weights": weights, "tail": tail, "level": level, "want": found, "some": some}


def sums():
    age, dose, groups, sex = draw(60, 0, 9), draw(60, 0, 2), three_groups(60), [float(r.randrange(2)) for _ in range(60)]
    y = [50 + 0.3 * u + v * (2 - 0.2 * u) + 3 * g - 2 * g * v + r.gauss(0, 4) for u, v, g in zip(age, dose, groups[0])]
    yes = [int(r.random() < 1 / (1 + math.exp(-0.1 * u + 1.2 * s - 0.08 * u * s - 0.4))) for u, s in zip(age, sex)]
    return [
        summed("a number in one group", "line", [age], [sex], [dose], y, [1.0, 0.0, 1.0, 0.0]),
        summed("two numbers", "line", [dose], [age], [], y, [1.0, 0.0, 7.5], 0.9, "greater"),
        summed("groups at a number", "line", groups, [dose], [age], y, [1.0, -1.0, 0.0, 1.5, -1.5, 0.0]),
        summed("odds in one group", "logistic", [age], [sex], [dose], yes, [1.0, 0.0, 1.0, 0.0]),
        summed("odds of a group at a number", "logistic", [sex], [age], [], yes, [1.0, 0.0, -4.0], 0.99, "less"),
    ]


data["sums"] = sums()


def waited(n, mean, seen, whole=True):
    """Waits, and whether each ended with the event before the subject was last seen."""
    pairs = [(r.weibullvariate(mean, 1.2), r.uniform(0, seen) if seen else math.inf) for _ in range(n)]
    return [float(math.ceil(min(t, c))) if whole else min(t, c) for t, c in pairs], [t <= c for t, c in pairs]


def wait_case(name, groups, level=0.95, tail="two_sided"):
    """For each group the proportion still waiting at some times, two quantiles and an average, and then all of them compared."""
    out = {"name": name, "groups": [{"lengths": w, "happened": e} for w, e in groups], "level": level, "tail": tail, "still": [], "quantiles": [], "averages": []}
    until = 0.8 * min(max(w) for w, _ in groups)
    for w, e in groups:
        s = SurvfuncRight(np.array(w), np.array(e, int))
        assert np.allclose(s.surv_prob, [float(x[3]) for x in survival.steps(w, e)]), name
        out["still"].append([[t, *(float(x) if not isinstance(x, Fraction) else float(x) for x in survival.waiting(w, e, t, level))] for t in (0.0, 0.3 * max(w), 0.7 * max(w), max(w))])
        out["quantiles"].append([[p, *(None if v is None or math.isinf(v) else float(v) for v in survival.quantile(w, e, p, level))] for p in (0.25, 0.5)])
        out["averages"].append([until, *(float(v) for v in survival.average(w, e, until, level))])
    expected, found = survival.log_rank(groups)
    chi, p = survdiff(np.concatenate([w for w, _ in groups]), np.concatenate([e for _, e in groups]).astype(int), np.concatenate([[i] * len(w) for i, (w, _) in enumerate(groups)]))
    assert np.isclose(chi, found[0]) and np.isclose(p, found[2]), name
    out["expected"], out["rank"] = [float(v) for v in expected], [found[0], found[2], found[3]]
    (a, one, *_), (b, two, *_) = [survival.average(w, e, until, level) for w, e in groups[:2]]
    error, (left, right) = mpmath.sqrt(one**2 + two**2), ends(tail, level)
    z, value = float((a - b) / error), float(a - b)
    out["apart"] = want(value, [value - float(error) * stats.norm.isf(left) if left else -math.inf, value + float(error) * stats.norm.isf(right) if right else math.inf],
                        {"two_sided": 2 * stats.norm.sf(abs(z)), "less": stats.norm.cdf(z), "greater": stats.norm.sf(z)}[tail], z)
    return out


def hazard_case(name, columns, effects, seen, tail="two_sided", level=0.95, whole=True, within=None):
    middle = [sum(c) / len(c) for c in columns]
    rows = [waited(1, 20 * math.exp(-sum(e * (v - m) for e, v, m in zip(effects, row, middle))), seen, whole) for row in zip(*columns)]
    waits, happened = [w[0] for w, _ in rows], [e[0] for _, e in rows]
    k, q, weights = len(columns), [m + 0.5 for m in middle], [1.0] + [-0.5] * (len(columns) - 1)
    time = sorted(t for i, (t, e) in enumerate(rows) for t, e in zip(t, e) if e and not (within and within[i]))
    time = time[len(time) // 2]
    w = survival.cox(columns, waits, happened, level, tail, q, [k - 2, k - 1], weights, time, within)
    fit = PHReg(waits, np.array(columns).T - middle, status=np.array(happened, int), ties="efron", strata=None if within is None else np.array(within)).fit(disp=0)
    assert np.allclose(fit.params, [w[f"x{j}.log"] for j in range(k)], rtol=1e-6) and abs(fit.llf - w["log"]) < 1e-7, name
    return {"name": name, "columns": columns, "waits": waits, "happened": happened, "within": within or [], "tail": tail, "level": level, "q": q, "time": time, "weights": weights,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"), "whole": [w["r2"], w["log"], w["concordance"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]],
            "at": [w["at.value"], w["at.low"], w["at.high"]], "steady": [[w[f"steady{j}.stat"], w[f"steady{j}.p"]] for j in [*range(k), "all"]]}


# The two groups of Freireich's trial of 1963, weeks until leukemia came back, which many textbooks use.
FREIREICH = [([6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35], [v == 1 for v in [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]]),
             ([1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23], [True] * 21)]
data["waits"] = [
    wait_case("leukemia", [([float(v) for v in w], e) for w, e in FREIREICH]),
    wait_case("many ties", [waited(60, 5, 9), waited(25, 8, 12), waited(40, 4, 9)], 0.9, "greater"),
    wait_case("no ties", [waited(30, 10, 25, False), waited(12, 14, 30, False)], 0.99, "less"),
    wait_case("everyone seen to the end", [waited(20, 10, 0), waited(15, 15, 0)], 0.8),
    wait_case("mostly open", [waited(50, 90, 20, False), waited(40, 60, 20, False), waited(6, 30, 20, False)]),
]
data["hazards"] = [
    hazard_case("two numbers", [draw(50, 0, 1), draw(50, 60, 9)], [0.6, -0.04], 60),
    hazard_case("a category and a number", [draw(90, 20, 4), *three_groups(90)], [0.1, 0.7, -0.5], 50, "greater", 0.9),
    hazard_case("many ties", [draw(80, 5, 2, 0), draw(80, 0, 1, 1)], [0.2, 0.5], 40, "less"),
    hazard_case("no ties, all seen", [draw(40, 0, 1), draw(40, 0, 1)], [1, 0], 0, level=0.99, whole=False),
    hazard_case("few events", [draw(40, 0, 1), draw(40, 0, 1)], [0.5, -0.5], 7, level=0.8, whole=False),
]
centers = [i % 3 + (i > 70) for i in range(90)]
data["hazards"] += [
    hazard_case("compared within centers", [[v + 0.3 * c for v, c in zip(draw(90, 0, 1), centers)], [float(r.randrange(2)) for _ in range(90)]], [0.4, 0.8], 45, within=centers),
    hazard_case("within small groups", [draw(40, 0, 1), draw(40, 5, 1)], [0.7, -0.3], 30, "greater", 0.9, whole=False, within=[i // 4 for i in range(40)]),
]


def within_case(name, strata):
    """The log-rank test when groups are only compared inside each stratum."""
    expected, found = survival.log_rank(*strata)
    rows = [(w, e, g, s) for s, groups in enumerate(strata) for g, (ws, es) in enumerate(groups) for w, e in zip(ws, es)]
    chi, p = survdiff(*(np.array(v) for v in ([x[0] for x in rows], [int(x[1]) for x in rows], [x[2] for x in rows])), strata=np.array([x[3] for x in rows]))
    assert np.isclose(chi, found[0]) and np.isclose(p, found[2]), name
    return {"name": name, "strata": [[{"lengths": w, "happened": e} for w, e in groups] for groups in strata], "expected": [float(v) for v in expected], "rank": [found[0], found[2], found[3]]}


data["within"] = [
    within_case("three centers", [[waited(20, 5 * c, 30), waited(14, 8 * c, 30)] for c in (1, 2, 4)]),
    within_case("a group that is missing", [[waited(12, 5, 20), waited(9, 9, 20), waited(8, 7, 20)], [waited(15, 9, 20), ([], []), waited(10, 4, 20)]]),
]


def curved(name, xs, shares, at):
    """The natural spline in Harrell's form, from fractions of the numbers as they are stored."""
    knots = [float(np.quantile(xs, p)) for p in shares]
    t = [Fraction(k) for k in knots]
    cube = lambda v: max(v, Fraction(0)) ** 3
    def row(x):
        x = Fraction(x)
        return [float(x)] + [float((cube(x - k) - cube(x - t[-2]) * (t[-1] - k) / (t[-1] - t[-2]) + cube(x - t[-1]) * (t[-2] - k) / (t[-1] - t[-2])) / (t[-1] - t[0]) ** 2) for k in t[:-2]]
    return {"name": name, "xs": xs, "count": len(shares), "knots": knots, "at": at, "rows": [row(x) for x in at]}


SPANS = {3: [0.1, 0.5, 0.9], 4: [0.05, 0.35, 0.65, 0.95], 5: [0.05, 0.275, 0.5, 0.725, 0.95], 6: [0.05, 0.23, 0.41, 0.59, 0.77, 0.95], 7: [0.025, 0.1833, 0.3417, 0.5, 0.6583, 0.8167, 0.975]}
data["curves"] = [curved(f"{k} knots", xs, SPANS[k], [min(xs) - 5.0, *(float(np.quantile(xs, p)) for p in (0, 0.07, 0.3, 0.5, 0.8, 0.96, 1)), max(xs) + 1000.0]) for k, xs in ((k, draw(50, 40, 12, 1)) for k in SPANS)]


def event_power(ratio, events, share, tail, level):
    """Schoenfeld's formula, with 30 digits."""
    m = mpmath.mp.clone(); m.dps = 30
    z = lambda out: m.sqrt(2) * m.erfinv(1 - 2 * m.mpf(out))
    left, right = [m.mpf(v) for v in ((1 - m.mpf(str(level))) / 2,) * 2] if tail == "two_sided" else ((0, 1 - m.mpf(str(level))) if tail == "greater" else (1 - m.mpf(str(level)), 0))
    mean = m.log(m.mpf(ratio)) * m.sqrt(m.mpf(events) * m.mpf(share) * (1 - m.mpf(share)))
    return {"kind": "hazards", "of": [ratio, events, share], "tail": tail, "level": level, "power": float((m.ncdf(mean - z(right)) if right else 0) + (m.ncdf(-z(left) - mean) if left else 0))}


data["powers"] += [event_power(2.0, 65.0, 0.5, "two_sided", 0.95), event_power(0.7, 200.5, 0.25, "less", 0.9), event_power(1.1, 30.0, 0.5, "greater", 0.99), event_power(0.5, 20.0, 0.5, "two_sided", 0.95)]
# These have random numbers of their own, so that the cases above stay as they are.
own = random.Random(9)
some = lambda n, mean, sd, digits=2: [round(own.gauss(mean, sd), digits) for _ in range(n)]
# From its own seed, so that the data below stays the same.
apart = random.Random(10)
far = lambda n, mean, sd, digits=2: [round(apart.gauss(mean, sd), digits) for _ in range(n)]
MEDIUM = 0.7071067811865476
beliefs = [
    (("one, a difference", some(12, 101.5, 3)), {"width": MEDIUM, "against": 100.0}),
    (("one, none", some(40, 0, 1)), {"width": 1.0, "margin": 0.2, "level": 0.9}),
    (("one, flat", some(9, 5, 2)), {"against": 4.0}),
    (("two values", [1.0, 2.5]), {"width": 0.5, "margin": 0.5}),
    (("two groups", some(14, 10, 2), some(9, 7.5, 2), MEDIUM), {}),
    (("two groups, strong", some(60, 30, 2), some(80, 20, 2), 1.4142135623730951, 0.99), {"margin": 9.0}),
    (("two groups, flat, spreads of their own", some(6, 10, 5), some(30, 8, 1)), {}),
    (("two groups, flat, very few", [3.0, 4.5], [1.0, 1.75, 2.5]), {"level": 0.8}),
    # Far from the middle only unlikely parts of the blend matter, and up to 0.11.0 the slices there were too wide: 7 or 5 digits were right.
    (("two groups, flat, far apart", far(300, 100, 17, 0), far(100, 30, 1, 1)), {}),
    (("one, a narrow prior and a wide margin", far(60, 0, 1), None, 1e-6), {"margin": 2.3}),
    (("two groups, a narrow prior and a wide margin", far(50, 1, 1), far(40, 0.9, 1), 1e-5), {"margin": 3.0}),
]
parts = [
    (((7, 20),), {"against": 0.5}), (((0, 15), (0.5, 0.5)), {"against": 0.1}), (((310, 1000), (2.0, 8.0), 0.9, 0.3), {}),
    # The chance of more than 0.1 above is 4e-12, and came out as 0 up to 0.8.0.
    (((333, 400, 90, 90), (1.0, 1.0), 0.9), {"margin": 0.1}),
    (((12, 80, 5, 78),), {}), (((0, 9, 4, 10), (0.5, 0.5), 0.9), {}), (((30, 400, 3, 7), (3.0, 1.5), 0.99), {"margin": 0.1}), (((20, 20, 11, 12),), {"margin": 0.2}),
]
x, some_y = some(15, 5, 2), some(15, 0, 1)
follows = lambda by: [round(by * a + b, 2) for a, b in zip(x, some_y)]
strong = [round(3 * a + 0.01 * b, 4) for a, b in zip(x, some_y)]
known = [
    ("relations", {"a": x, "b": follows(0.3), "margin": 0.1}), ("relations", {"a": x, "b": follows(-1.0), "prior": [0.3, 0.0], "level": 0.9}),
    ("relations", {"a": x, "b": strong, "prior": [2.0, 0.0], "margin": 0.99}), ("relations", {"a": x[:4], "b": some_y[:4], "margin": 0.5}),
    ("slopes", {"a": x, "b": follows(0.3), "prior": [0.3535533905932738, 0.0], "margin": 0.1}), ("slopes", {"a": x, "b": strong, "prior": [1.0, 0.0], "against": 2.9, "level": 0.99}),
    ("slopes", {"a": x, "b": follows(-0.5), "prior": [0.0, 0.0], "margin": 0.2}), ("slopes", {"a": x[:3], "b": some_y[:3], "prior": [0.1, 0.0]}),
    ("slopes", {"a": x[:5], "b": strong[:5], "prior": [0.3535533905932738, 0.0], "margin": 0.5}),
    ("rates", {"events": [12], "exposure": [340.0], "prior": [2.0, 100.0], "against": 0.05}), ("rates", {"events": [0], "exposure": [8.5], "against": 0.1, "level": 0.9}),
    ("rates", {"events": [12, 25], "exposure": [340.0, 310.0], "prior": [2.0, 100.0]}), ("rates", {"events": [0, 3], "exposure": [10.0, 30.0], "prior": [0.5, 0.0]}),
    ("rates", {"events": [4100, 3900], "exposure": [1.5, 1.6], "prior": [1.0, 0.001], "level": 0.99}),
]
data["clumps"] = [
    in_clumps("events in some time", [draw(40, 60, 8), draw(40, 0, 1)], [0.05, 0.3], 0.4, 0.8, draw(40, 12, 2, 1)),
    in_clumps("a category and a number", [draw(70, 20, 4), *three_groups(70)], [0.1, 0.5, -0.7], 8, 0.3, tail="greater", level=0.9),
    in_clumps("no clumps", [draw(30, 5, 2, 0)], [0.1], 4, 0, events=[4, 3, 5, 4, 4, 5, 3, 4, 6, 4] * 3, tail="less"),
    in_clumps("large counts", [draw(30, 0, 1), draw(30, 1e5, 10)], [0.2, 0.01], 3e4, 0.02, level=0.99),
    in_clumps("mostly none", [draw(60, 0, 1), draw(60, 0, 1)], [0.8, 0.2], 0.5, 3),
    # One row far out makes two sizes of clumps better than those around them.
    in_clumps("two tops", [[-0.32, -1.9, 0.96, -0.36, -0.85]], [], 1, 1, events=[6, 3, 150, 20, 5]),
    in_clumps("two tops and the other wins", [[2.0, -0.5, 0.4, 1.2, -0.7]], [], 1, 1, events=[45, 4, 0, 11, 0]),
    # The best one changes on the way to an end of the interval.
    in_clumps("tops that trade places", [[0.0, 1.0, 0.0, 1.0]], [], 1, 1, events=[1, 11, 0, 1]),
    in_clumps("tops that trade places again", [[0.0, 1.0] * 4], [], 1, 1, events=[0, 0, 5, 1, 3, 0, 0, 0]),
    # Values past an end fit again, without clumps.
    in_clumps("two stretches that fit", [[4.0, 6.0, 5.0, 0.0, 2.0, 3.0, 6.0, 5.0, 3.0, 4.0, 5.0, 2.0], [3.29, 5.82, 4.91, -0.01, 1.94, 2.85, 5.32, 5.04, 3.21, 4.34, 4.78, 1.61], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 3.0, 2.0, 2.0, 2.0, 3.0, 0.0, 5.0, 1.0, 6.0, 4.0, 6.0], [4.0, 4.0, 4.0, 2.0, 6.0, 1.0, 2.0, 5.0, 4.0, 0.0, 2.0, 0.0]], [], 1, 1, events=[40, 4, 0, 0, 0, 0, 9, 0, 14, 0, 1, 0], level=0.8),
    # Its two tops are close to each other.
    in_clumps("two stretches and near tops", [[4.0, 6.0, 5.0, 0.0, 2.0, 3.0, 6.0, 5.0, 3.0, 4.0, 5.0, 2.0], [3.29, 5.82, 4.91, -0.01, 1.94, 2.85, 5.32, 5.04, 3.21, 4.34, 4.78, 1.61], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 3.0, 2.0, 2.0, 2.0, 3.0, 0.0, 5.0, 1.0, 6.0, 4.0, 6.0], [4.0, 4.0, 4.0, 2.0, 6.0, 1.0, 2.0, 5.0, 4.0, 0.0, 2.0, 0.0]], [], 1, 1, events=[0, 1, 0, 10, 0, 14, 4, 0, 40, 0, 0, 9]),
    in_clumps("clumps only at the ends", [[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]], [], 1, 1, events=[2, 0, 1, 0, 0, 2, 1, 0]),
]


def amounts(name, columns, effects, mean, variation, tail="two_sided", level=0.95, values=None):
    """As `counted`, for values above 0 whose standard deviation is `variation` times their mean."""
    middle, rand = [sum(c) / len(c) for c in columns], np.random.default_rng(len(name))
    values = values or [float(f"{mean * math.exp(sum(e * (v - m) for e, v, m in zip(effects, row, middle))) * rand.gamma(1 / variation**2, variation**2):.6g}") for row in zip(*columns)]
    k, q = len(columns), [m + 0.5 for m in middle]
    weights, together = [1.0] + [-0.5] * (k - 1), [max(k - 2, 0), k - 1][-k:]
    w = gamma(columns, values, level, tail, q, together, weights)
    fit = GLM(values, add_constant(np.array(columns).T - middle), family=families.Gamma(families.links.Log())).fit(start_params=[w["intercept"] + sum(w[f"x{j}.log"] * m for j, m in enumerate(middle)), *(w[f"x{j}.log"] for j in range(k))], tol=1e-15, maxiter=500, scale="X2")
    assert np.allclose(fit.params[1:], [w[f"x{j}.log"] for j in range(k)], rtol=1e-6) and abs(fit.scale / w["variation"] ** 2 - 1) < 1e-7, name
    assert abs(1 - fit.deviance / fit.null_deviance - w["r2"]) < 1e-7, name
    return {"name": name, "columns": columns, "values": values, "tail": tail, "level": level, "q": q, "weights": weights, "together": together,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"),
            "whole": [w["intercept"], w["r2"], w["variation"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]], "at": [w["at.value"], w["at.low"], w["at.high"]]}


data["amounts"] = [
    amounts("costs", [draw(40, 60, 8), draw(40, 0, 1)], [0.05, 0.3], 2000, 0.9),
    amounts("a category and a number", [draw(70, 20, 4), *three_groups(70)], [0.1, 0.5, -0.7], 8, 0.5, tail="greater", level=0.9),
    amounts("close together", [draw(30, 5, 2, 0)], [0.0003], 1e6, 0.001, tail="less"),
    amounts("very long tail", [draw(60, 0, 1), draw(60, 1e5, 10)], [0.8, 0.02], 1e-6, 2.5, level=0.99),
    amounts("few rows", [[1.0, 2.0, 3.0, 4.0]], [], 1, 1, values=[1.5, 0.7, 6.0, 4.0], level=0.8),
]

def in_trials(name, columns, effects, odds, trials, rho=0.0, spread="measured", tail="two_sided", level=0.95, hits=None):
    """As `counted`, for hits out of trials. With `rho` above 0 the chance differs from row to row (beta-binomial)."""
    middle, rand = [sum(c) / len(c) for c in columns], np.random.default_rng(len(name))
    chances = [1 / (1 + math.exp(-odds - sum(e * (v - m) for e, v, m in zip(effects, row, middle)))) for row in zip(*columns)]
    if rho: chances = [rand.beta(p * (1 / rho - 1), (1 - p) * (1 / rho - 1)) for p in chances]
    hits = hits or [int(rand.binomial(t, p)) for t, p in zip(trials, chances)]
    k, q = len(columns), [m + 0.5 for m in middle]
    weights, together = [1.0] + [-0.5] * (k - 1), [max(k - 2, 0), k - 1][-k:]
    w = binomial(columns, hits, trials, spread == "measured", level, tail, q, together, weights)
    both = np.array([[h, t - h] for h, t in zip(hits, trials)])
    fit = GLM(both, add_constant(np.array(columns).T - middle), family=families.Binomial()).fit(tol=1e-15, scale="X2" if spread == "measured" else None)
    assert np.allclose(fit.params[1:], [w[f"x{j}.log"] for j in range(k)], rtol=1e-8) and abs(fit.pearson_chi2 / fit.df_resid / w["dispersion"] - 1) < 1e-8, name
    assert abs(1 - fit.deviance / fit.null_deviance - w["r2"]) < 1e-8 and abs(stats.binom.logpmf(hits, trials, fit.mu).sum() / w["log"] - 1) < 1e-7, name
    return {"name": name, "columns": columns, "hits": hits, "trials": trials, "spread": spread, "tail": tail, "level": level, "q": q, "weights": weights, "together": together,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"),
            "whole": [w["intercept"], w["r2"], w["dispersion"], w["log"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]], "at": [w["at.value"], w["at.low"], w["at.high"]],
            "apart": in_chances(name, columns, Trials(hits, trials, spread == "measured"), level, fit=lambda c: fit.predict(add_constant(np.array(c).T - middle, has_constant="add")))}


seeds = pd.read_csv(ROOT / "examples" / "seeds.csv")
kind, extract = [float(v.endswith("73")) for v in seeds.species], [float(v == "cucumber") for v in seeds.extract]
data["trials"] = [
    in_trials("Crowder's seeds", [kind, extract, [a * b for a, b in zip(kind, extract)]], [], 0, seeds.seeds.tolist(), hits=seeds.germinated.tolist()),
    in_trials("a category and a number", [draw(70, 20, 4), *three_groups(70)], [0.1, 0.5, -0.7], 0.3, [r.randint(1, 40) for _ in range(70)], 0.1, tail="greater", level=0.9),
    in_trials("independent trials", [draw(50, 5, 2, 0), draw(50, 3, 2, 0)], [0.1, 0.2], -1, [r.randint(1, 9) for _ in range(50)], spread="binomial", tail="less"),
    in_trials("many trials and few hits", [draw(30, 0, 1), draw(30, 1e5, 10)], [0.4, 0.01], -11, [r.randint(10**6, 10**8) for _ in range(30)], 1e-6, level=0.99),
    in_trials("nearly all are hits", [draw(40, 0, 1)], [0.5], 7, [r.randint(500, 20000) for _ in range(40)], spread="binomial"),
    # Some rows are more than 10 times as far from the model as it expects.
    in_trials("rows far away", [[6.0, 1.0, 1.0, 6.0, 6.0, 5.0, 5.0, 3.0, 1.0, 3.0, 2.0, 6.0], [6.098, 0.94744, -0.17393, 5.708, 5.8625, 4.9605, 5.0495, 3.0958, 1.4534, 2.9368, 2.7495, 6.1679], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]], [], 0, [5, 7, 2, 6, 4, 8, 7, 8, 1, 2, 4, 7], hits=[3, 7, 2, 5, 4, 8, 7, 5, 1, 2, 4, 7]),
    # With one trial for each row the average is all but flat far from the best model.
    in_trials("one trial each", [[-0.365, -0.188, 1.087, 1.405, 0.846, -0.04], [0.989, -0.478, 1.591, 1.217, 0.354, -0.983]], [], 0, [1, 1, 1, 1, 1, 1], hits=[1, 0, 0, 0, 1, 1]),
    # The furthest end of the difference is one that a search from the edge of what fits goes past.
    in_trials("an end inside", [[2.517, 0.214, -0.025, -0.643, 1.648, 0.374, -0.714, -0.492, -0.601], [0.293, -0.506, -1.386, -1.149, 0.075, -0.579, -0.899, -0.512, 1.998]], [], 0, [1, 1, 1, 1, 1, 1, 1, 1, 1], spread="binomial", level=0.9, hits=[0, 0, 1, 0, 1, 1, 0, 0, 0]),
    in_trials("few rows", [[1.0, 2.0, 3.0, 4.0, 5.0]], [], 0, [3, 20, 1, 9, 12], hits=[1, 4, 0, 6, 11], level=0.8),
]

def simulated(name, xs, above, level):
    """What `xs` say when each is a draw of a simulation."""
    n, m, hits = len(xs), stats.ttest_1samp(xs, 0).confidence_interval(level), sum(x > above for x in xs)
    share, places = stats.binomtest(hits, n).proportion_ci(level, "wilson"), []
    for p in (0.02, 0.1, 0.5, 0.75, 0.97):
        i = stats.quantile_test(xs, p=p).confidence_interval(level)
        places.append([p, None, None, None] if math.isnan(i.low) or math.isnan(i.high) else [p, float(np.quantile(xs, p)), float(i.low), float(i.high)])
    return {"name": name, "xs": xs, "above": above, "level": level, "mean": [float(np.mean(xs)), float(stats.sem(xs)), float(m.low), float(m.high)],
            "chance": [hits / n, math.sqrt(hits * (n - hits) / n) / n, float(share.low), float(share.high)], "places": places}


def on_grid(times):
    return [x for x, n in times.items() for _ in range(n)]


def blended(name, xs, k, same):
    """The top that a wide search with 18 digits finds, and where its groups are as probable as each other."""
    ln, share, mean, sd = mixture(xs, k, same)
    log = lambda j, x: math.log(share[j]) - math.log(sd[j]) - ((x - float(mean[j])) / float(sd[j])) ** 2 / 2
    wide = 20 * (max(xs) - min(xs)); where = np.linspace(min(xs) - wide, max(xs) + wide, 400001); top = np.argmax([[log(j, x) for x in where] for j in range(k)], 0)
    borders = [brentq(lambda x: log(top[i], x) - log(top[i + 1], x), where[i], where[i + 1], xtol=1e-14, rtol=1e-15) for i in range(len(where) - 1) if top[i] != top[i + 1]]
    each = lambda x: (lambda p: p / p.sum())(np.exp([log(j, x) for j in range(k)]))
    return {"name": name, "xs": xs, "same": same, "ln": ln, "groups": [[float(v) for v in g] for g in zip(share, mean, sd)], "borders": borders, "mixed_up": 1 - float(np.mean([each(x).max() for x in xs])), "at": [float(p) for p in each(xs[0])]}


own = random.Random(5)
flippers = pd.read_csv(ROOT / "examples" / "penguins.csv").flipper_length_mm.dropna().tolist()
# Speeds of galaxies in 1000 km/s, by Roeder (1990), as in many papers about mixtures.
galaxies = [9.172, 9.35, 9.483, 9.558, 9.775, 10.227, 10.406, 16.084, 16.17, 18.419, 18.552, 18.6, 18.927, 19.052, 19.07, 19.33, 19.343, 19.349, 19.44, 19.473, 19.529, 19.541, 19.547, 19.663, 19.846, 19.856, 19.863, 19.914, 19.918, 19.973, 19.989, 20.166, 20.175, 20.179, 20.196, 20.215, 20.221, 20.415, 20.629, 20.795, 20.821, 20.846, 20.875, 20.986, 21.137, 21.492, 21.701, 21.814, 21.921, 21.96, 22.185, 22.209, 22.242, 22.249, 22.314, 22.374, 22.495, 22.746, 22.747, 22.888, 22.914, 23.206, 23.241, 23.263, 23.484, 23.538, 23.542, 23.666, 23.706, 23.711, 24.129, 24.285, 24.289, 24.366, 24.717, 24.99, 25.633, 26.96, 26.995, 32.065, 32.789, 34.279]
data["mixtures"] = [
    blended("penguin flippers", flippers, 2, True), blended("penguin flippers, spreads of their own", flippers, 2, False),
    blended("galaxies", galaxies, 4, False), blended("two groups of galaxies", galaxies, 2, True),
    blended("a narrow group inside a wide one", [own.gauss(1, 5) for _ in range(150)] + [own.gauss(0, 0.5) for _ in range(100)], 2, False),
    blended("far from 0", [1e4 + own.gauss(own.choice([0, 6, 12]), 1) for _ in range(200)], 3, True),
    blended("a tight group", [own.gauss(10, 2) for _ in range(180)] + [own.gauss(11, 0.05) for _ in range(20)], 2, False),
    blended("groups of 5 and 6", [57.693, 47.195, 47.888, 56.202, 47.73, 48.057, 56.002, 47.602, 47.539, 48.043, 55.451, 54.62, 48.109, 48.103, 47.83, 47.991, 47.69, 47.77, 47.95, 55.949, 47.857, 47.915, 47.7, 48.159, 47.754, 55.524, 55.938, 57.084, 46.782, 56.165, 48.361, 48.43, 55.768, 47.696, 47.912, 47.704, 47.472, 48.051, 48.189, 56.83, 47.898, 47.901, 47.685, 48.467, 47.887, 48.14, 47.636, 47.931, 56.367, 53.702, 47.43, 47.983, 47.438, 47.277, 58.212, 47.835, 48.157, 47.606, 47.691, 48.15, 55.217, 47.373, 47.344, 55.532, 55.997, 47.556, 55.798, 47.611, 47.479, 47.499, 48.399, 47.868, 47.978, 47.569, 56.325, 48.43, 56.026, 47.496, 56.091, 47.303, 47.912, 57.572, 47.777, 56.786, 56.151, 55.831, 55.806, 55.276, 48.324, 47.815, 55.735, 56.359, 55.237, 47.576, 56.025, 48.209, 47.761, 48.192, 48.121, 47.594, 48.39, 54.596, 48.063, 47.786, 47.396, 47.548, 56.689, 48.085, 47.934, 48.312, 48.063, 47.586, 48.302, 47.254, 48.307, 47.258, 48.594, 47.413, 48.043, 47.12, 56.004, 55.989, 48.113, 47.915, 54.521, 57.001, 47.723, 55.24, 47.092, 55.505, 48.218, 48.159, 53.754, 47.448, 47.825, 47.795, 56.148, 47.823, 55.146, 47.464, 47.869, 47.764, 47.901, 47.717, 47.014, 47.565, 56.046, 48.321, 48.12, 56.264], 4, True),
    # The search missed these before it cut the values in the best way first: a grid of 0.5, groups of very different sizes, one spread.
    blended("two pairs of close groups", on_grid({-0.5: 4, 0.0: 78, 0.5: 114, 1.0: 9, 4.0: 1, 4.5: 15, 5.0: 54, 5.5: 24, 6.0: 1}), 4, True),
    blended("three small groups and a large one", on_grid({-7.5: 2, -6.0: 1, -5.0: 2, -4.5: 3, -4.0: 2, -3.5: 2, -3.0: 2, -2.5: 4, -2.0: 4, -1.0: 6, -0.5: 9, 0.0: 10, 0.5: 12, 1.0: 57, 1.5: 33, 2.0: 1}), 4, True),
]
own = random.Random(5)
data["simulations"] = [
    simulated("a normal distribution", [own.gauss(10, 3) for _ in range(500)], 12, 0.95),
    simulated("a long tail", [own.lognormvariate(0, 2) for _ in range(300)], 5, 0.9),
    simulated("whole numbers", [float(own.randint(0, 6)) for _ in range(400)], 5, 0.99),
    simulated("few draws", [own.random() for _ in range(100)], 0.98, 0.95),
]
def mixed_case(name, columns, effects, kinds, spreads, varying=(), slopes=(), noise=1.0, unit=1.0, tail="two_sided", level=0.95, digits=6, values=None):
    """Rows of the same subjects, checked against `statsmodels` where that has an answer. `spreads` are those of the levels of each kind. `values` replaces random ones."""
    n, k, rand = len(columns[0]), len(columns), np.random.default_rng(len(name))
    levels, turns = [rand.normal(0, s, max(of) + 1) for of, s in zip(kinds, spreads)], [rand.normal(0, s, max(kinds[0]) + 1) for s in slopes]
    values = values or [float(f"{unit * (sum(e * c[i] for e, c in zip(effects, columns)) + sum(l[of[i]] for l, of in zip(levels, kinds)) + sum(t[kinds[0][i]] * columns[v][i] for t, v in zip(turns, varying)) + rand.normal(0, noise)):.{digits}g}") for i in range(n)]
    q, weights, together = [sum(c) / n + 0.5 for c in columns], [1.0] + [-0.5] * (k - 1), [max(k - 2, 0), k - 1][-k:]
    w = mixed(columns, values, [(of, list(varying) if j == 0 else []) for j, of in enumerate(kinds)], level, tail, weights, together, q)
    if len(kinds) == 1 and not varying and w["s0.sd"] > 0:
        fit = MixedLM(values, add_constant(np.array(columns).T), groups=kinds[0]).fit(reml=True, method=["bfgs", "cg"], gtol=1e-9)
        assert np.allclose(fit.fe_params, [w["intercept"], *(w[f"x{j}.value"] for j in range(k))], rtol=1e-4) and abs(fit.scale**0.5 / w["sd"] - 1) < 1e-4, name
    return {"name": name, "columns": columns, "values": values, "subjects": [{"of": of, "varying": list(varying) if j == 0 else []} for j, of in enumerate(kinds)], "tail": tail, "level": level, "q": q, "weights": weights, "together": together,
            "each": [of(w, f"x{j}") for j in range(k)], "sum": of(w, "sum"), "errors": [x for j in range(k) for x in (w[f"x{j}.error"], w[f"x{j}.df"])],
            "whole": [w["intercept"], w["sd"], w["ln"], w["r2"], w["r2all"], w["all.stat"], w["all.df2"], w["all.p"], w["some.stat"], w["some.df2"], w["some.p"], w["at.value"], w["at.low"], w["at.high"]],
            "differ": [[w[f"s{j}.sd"], w[f"s{j}.share"], *(x for h in range(len(varying) if j == 0 else 0) for x in (w[f"s0.slope{h}"], w.get(f"s0.with{h}", 9.0)))] for j in range(len(kinds))]}


blocks = lambda m, each: [s for s in range(m) for _ in range(each)]
weeks = lambda m, each: [float(t) for _ in range(m) for t in range(each)]
data["mixed"] = [
    mixed_case("patients over time", [weeks(12, 4), [float(s % 2) for s in blocks(12, 4)]], [-0.4, 0.8], [blocks(12, 4)], [1.5]),
    mixed_case("their own slopes", [weeks(10, 5)], [0.6], [blocks(10, 5)], [2.0], [0], [0.5], tail="greater", level=0.9),
    mixed_case("classes in schools", [draw(60, 10, 3), draw(60, 0, 1)], [0.1, 0.3], [[own.randrange(12) for _ in range(60)]] , [1.0], unit=1000.0, tail="less"),
    mixed_case("two kinds inside each other", [draw(72, 10, 3), [float(s % 2) for s in blocks(12, 6)]], [0.1, 0.5], [blocks(12, 6), blocks(4, 18)], [0.8, 1.5], level=0.99),
    mixed_case("two kinds that cross", [draw(50, 0, 1)], [0.5], [[i % 10 for i in range(50)], [own.randrange(4) for _ in range(50)]], [1.0, 2.0], unit=0.001),
    mixed_case("no difference at all between subjects", [weeks(8, 3), [float(s % 2) for s in blocks(8, 3)]], [1.0, 0.0], [blocks(8, 3)], [0.0]),
    mixed_case("four subjects, two slopes, and a category", [weeks(4, 8), [float(i % 3 == 1) for i in range(32)], [float(i % 3 == 2) for i in range(32)]], [0.3, 1.0, 2.0], [blocks(4, 8)], [1.0], [0], [0.3]),
    # The likelihood is almost flat in how bases and slopes go together, and highest where they do so entirely.
    mixed_case("bases that hardly differ next to slopes", [[1.73, -0.41, 0.191, 1.188, -0.332, -1.298, 1.026, -0.178, 1.892, 0.996, -0.39, -0.101, -0.155, 0.216, 0.324, -0.458, 1.169, -0.154, -1.405, -1.553, -0.486, 0.347, -0.028, 0.636], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], [0.0, 0.0], [[0, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 7]], [0.0], [0], [0.0], tail="less", level=0.99,
               values=[-7.54695925728784, 2.498378732050859, 0.38374796130542865, 3.7993840261070897, -0.7526111615605133, -2.7293955308721802, 1.1172312427168631, 1.4060435020198345, -3.360954700321514, -2.407587130115759, 1.7539388003929846, -1.3000999136383586, 0.9908684586159611, 0.21994059789130643, 1.983022284889458, 1.1742990001279827, -1.21452968711378, 0.6409381245348417, 2.755323365729998, 0.6931137004240432, -1.5933456142721043, 3.236465010239475, -0.42263405141340404, 1.3385109793279453]),
]
# Each takes up to 15 seconds.
def ratios_case(name, kind, columns, effects, subjects, sd, measured=True, level=0.95, exposure=(), of=(), clumps=0.0):
    """Outcomes of subjects whose bases differ, and what a calculation with 18 digits and more places for each base says about them."""
    # From its own seed, because these run side by side in any order.
    dice = random.Random(name); n = len(columns[0]); base = [dice.gauss(0, sd) for _ in range(max(subjects) + 1)]; logs = [effects[0] + sum(e * c[i] for e, c in zip(effects[1:], columns)) + base[subjects[i]] + dice.gauss(0, clumps) for i in range(n)]
    chance = [1 / (1 + math.exp(-x)) for x in logs]
    def events(mean):
        count, left = 0, math.exp(-mean) / dice.random()
        while left < 1: left /= dice.random(); count += 1
        return count
    if kind == "yes": ys = [int(dice.random() < c) for c in chance]; rows = [(y, 1 - y) for y in ys]
    elif kind == "trials": ys = [sum(dice.random() < c for _ in range(m)) for c, m in zip(chance, of)]; rows = [(y, m - y) for y, m in zip(ys, of)]
    else: exposure = list(exposure); ys = [events(math.exp(x) * (exposure[i] if exposure else 1)) for i, x in enumerate(logs)]; rows = [(y, np.log(np.longdouble(exposure[i] if exposure else 1))) for i, y in enumerate(ys)]
    return {"name": name, "kind": kind, "columns": columns, "ys": ys, "of": list(of), "exposure": list(exposure), "subject": subjects, "measured": measured, "level": level, "want": {"log_likelihood": None, **solved(columns, rows, subjects, kind == "counts", measured and kind != "yes", level, kind == "yes")}}


dice = random.Random(6)
uneven = [s for s in range(14) for _ in range(1 + s % 6)]
ratios = [
    (("yes over time", "yes", [weeks(12, 5), [float(s % 2) for s in blocks(12, 5)]], [-1.0, 0.4, 0.8], blocks(12, 5), 1.2), {}),
    (("yes, uneven and far apart", "yes", [[round(dice.gauss(0, 1), 2) for _ in uneven]], [0.5, 0.7], uneven, 3.0), {"level": 0.9}),
    (("yes, not apart", "yes", [weeks(9, 6)], [0.2, 0.0], blocks(9, 6), 0.0), {}),
    (("counts for a time", "counts", [weeks(8, 6), [float(s % 2) for s in blocks(8, 6)]], [0.2, -0.1, 0.5], blocks(8, 6), 0.7), {"exposure": [dice.choice([0.5, 1.0, 2.0]) for _ in range(48)], "clumps": 0.5}),
    (("independent events", "counts", [[round(dice.gauss(5, 2), 1) for _ in range(40)]], [0.5, 0.1], blocks(10, 4), 0.5), {"measured": False, "level": 0.99}),
    (("seeds on plates in trays", "trials", [[float(i % 2) for i in range(36)]], [-0.3, 0.6], blocks(9, 4), 0.8), {"of": [dice.randint(5, 30) for _ in range(36)], "clumps": 0.4}),
    (("independent trials", "trials", [[float(s % 2) for s in blocks(10, 3)], [round(dice.gauss(0, 1), 1) for _ in range(30)]], [0.0, 1.0, 0.3], blocks(10, 3), 1.0), {"of": [dice.randint(1, 12) for _ in range(30)], "measured": False}),
]


def picked(name, columns, ys, ordered, weights, tail="two_sided", level=0.95, pair=(2, 1)):
    """An outcome that is one of several categories, with or without an order."""
    X = np.array(columns).T
    p, middle = len(columns), X.mean(0)
    q = [float(m + 0.5 * s) for m, s in zip(middle, X.std(0))]
    some = [j for j in (p - 2, p - 1) if j >= 0]
    w = categories(columns, ys, ordered, level, tail, q, some, weights, pair)
    Z = (X - middle) / X.std(0)
    fit = OrderedModel(ys, Z, distr="logit").fit(disp=0, method="bfgs", gtol=1e-9, maxiter=2000) if ordered else MNLogit(ys, add_constant(Z)).fit(disp=0, method="newton", tol=1e-14)
    found = fit.params[:p] / X.std(0) if ordered else (np.array(fit.params)[1:] / X.std(0)[:, None]).ravel()
    names = [f"x{j}" for j in range(p)] if ordered else [f"x{j}.{k}" for j in range(p) for k in range(1, max(ys) + 1)]
    assert np.allclose(found, [w[f"{n}.log"] for n in names], rtol=1e-5, atol=1e-7) and abs(fit.llf - w["log"]) < 1e-7, name
    return {"name": name, "ordered": ordered, "columns": columns, "ys": ys, "tail": tail, "level": level, "q": q, "weights": weights, "pair": list(pair), "some": some,
            "each": [of(w, n) for n in names], "sum": of(w, "sum"), "starts": [w[f"start{k}"] for k in range(max(ys))], "whole": [w["r2"], w["log"], w["all.stat"], w["all.p"], w["some.stat"], w["some.p"]],
            "at": [[w[f"at{k}.{e}"] for e in ("value", "low", "high")] for k in range(max(ys) + 1)], "concordance": w.get("concordance"), "steady": [[w[f"steady{j}.stat"], w[f"steady{j}.p"]] for j in [*range(p), "all"]] if ordered else [],
            "apart": in_chances(name, columns, ys, level, ordered, fit=lambda c: fit.predict((np.array(c).T - middle) / X.std(0) if ordered else add_constant((np.array(c).T - middle) / X.std(0), has_constant="add")))}


pick = random.Random(7)
def graded(columns, effects, cuts):
    """How many of the cuts a value with logistic noise is above."""
    out = []
    for row in zip(*columns):
        u = pick.random()
        out.append(sum(sum(e * v for e, v in zip(effects, row)) + math.log(u / (1 - u)) > c for c in cuts))
    return out
def chosen(columns, effects):
    """One of several, where `effects` has a start and a change for each predictor, for every one but the first."""
    return [pick.choices(range(len(effects) + 1), [1.0, *(math.exp(e[0] + sum(b * v for b, v in zip(e[1:], row))) for e in effects)])[0] for row in zip(*columns)]
def some_of(n, mean, sd, digits=2): return [round(pick.gauss(mean, sd), digits) for _ in range(n)]
def yes(n): return [float(pick.randrange(2)) for _ in range(n)]
dose, sex, age = some_of(70, 0, 1), yes(70), some_of(70, 50, 12, 0)
picks = [
    (("three grades", [dose, sex], graded([dose, sex], [0.8, 0.6], [-0.5, 1.2]), True, [1.0, -1.0]), {}),
    (("six grades", [dose, sex, age], graded([dose, sex, age], [0.5, -0.7, 0.03], [0.2, 0.9, 1.6, 2.4, 3.5]), True, [0.0, 1.0, 10.0]), {"tail": "greater", "level": 0.9}),
    (("grades far from 0", [[1e5 + v for v in dose], sex], graded([dose, sex], [1.0, 0.0], [-1.0, 0.5, 2.5]), True, [0.5, 0.5]), {"tail": "less", "level": 0.99}),
    # Every row but one has the same grade or the one next to it.
    (("few of most grades", [[1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 9.0]], [0, 0, 1, 0, 0, 2, 0, 1, 0, 3], True, [2.0]), {"level": 0.8}),
    # The chance of the middle grade goes up and down again, and has several ends.
    (("grades with rows far away", [[-4.1, -0.9, -19.1, -1.0, -3.7, 0.0, 30.8, -0.0, 1.1, 0.1, 8.1, 5.9, 0.8, 1.5, 0.0, -0.2, -2.3, -0.0, -1.8, 7.4, -9.3, -0.6, -0.5, 0.4, -14.4, 0.5, 0.4, -0.7, -0.2, -1.2, -15.2, 7.7, -0.6, 0.5, 0.2, -1.9, 1.2, 1.7, -0.8, 1.4, -0.4, -0.1, 5.0, 0.8, 0.2, 0.2, -0.0, -40.5, 0.1, -11.8, 1.0, 1.2, 0.9, -10.5, 1.0, -4.4, -1.6, -0.2, -0.6, -12.7], [-4.2, -1.0, -19.7, -1.1, -3.5, 0.0, 30.8, -0.1, 0.6, 0.8, 8.1, 5.9, 0.7, 0.9, -0.3, -0.3, -2.3, -0.2, -1.8, 7.7, -9.3, -0.6, -0.4, 0.8, -14.5, 0.1, 0.5, -1.7, -0.5, -0.7, -14.8, 8.0, -0.4, 0.3, 0.2, -1.9, 0.6, 1.6, -1.1, 1.2, -0.4, 0.1, 4.9, 1.1, -0.9, -0.3, -0.7, -40.3, 0.2, -11.7, 1.8, 0.7, 0.8, -10.5, 0.6, -4.7, -1.9, -0.1, -0.7, -12.8], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [2, 1, 2, 1, 1, 2, 2, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 2, 2, 1, 1, 1, 2, 1, 2, 1, 1, 2, 0, 2, 2, 1, 1, 1, 1, 2, 1, 1, 0, 1, 1], True, [1.0, 1.0, 0.0]), {"level": 0.9}),
    (("three kinds", [dose, sex], chosen([dose, sex], [[0.2, 0.8, 0.0], [-0.5, -0.6, 1.0]]), False, [1.0, -1.0]), {}),
    (("five kinds", [dose, sex, age], chosen([dose, sex, age], [[0.5, 1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0.02], [0, -1, 0.5, 0]]), False, [1.0, 1.0, 0.0]), {"tail": "greater", "level": 0.9, "pair": (4, 2)}),
    (("kinds far from 0", [[1e5 + v for v in dose]], chosen([dose], [[0, 1.0], [0, 2.0]]), False, [0.5]), {"tail": "less", "level": 0.99, "pair": (0, 2)}),
]
with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
    later = [pool.submit(bayes.known_case, kind, **case) for kind, case in known]
    data["beliefs"], data["parts"] = [[j.result() for j in [pool.submit(f, *a, **k) for a, k in cases]] for f, cases in ((bayes.mean_case, beliefs), (bayes.share_case, parts))]
    data["known"] = [j.result() for j in later]
    later = [pool.submit(picked, *a, **k) for a, k in picks]
    data["ratios"] = [j.result() for j in [pool.submit(ratios_case, *a, **k) for a, k in ratios]]
    data["picks"] = [j.result() for j in later]
path = ROOT / "lib" / "answers_tests.blood"
text = json.dumps(data, separators=(",", ":"), default=float).replace("NaN", "null")
path.write_text(f'/// Written by tools/update_test_answers.py.\nnamespace bstats\n\npriv const ANSWERS: str = r#"{text}"#\n')
print(f"{path.relative_to(ROOT)}: {len(text)} characters")
