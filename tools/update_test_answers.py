# /// script
# requires-python = ">=3.11"
# dependencies = ["scipy==1.18.1", "statsmodels==0.15.0", "numpy", "pandas"]
# ///
"""Writes lib/answers_tests.blood: what SciPy and statsmodels say about small data sets.

    uv run tools/update_test_answers.py

What they don't have, such as intervals for a median difference, is worked out here by its definition,
with a list of every pair. The tests compare with the committed file and don't need Python.
"""
import json, math, pathlib, random
from fractions import Fraction
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.api import OLS, add_constant
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint, proportions_ztest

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
    out["hedges"] = (np.mean(a) - np.mean(b)) / pooled * (1 - 3 / (4 * (n + m - 2) - 1))
    return out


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
    spread = math.sqrt((1 + s.statistic**2 / 2) / (n0 - 3))
    at = lambda q: math.tanh(math.atanh(s.statistic) + spread * q)
    out["spearman"] = want(s.statistic, (at(stats.norm.ppf(left)) if left else -1, at(stats.norm.isf(right)) if right else 1), s.pvalue, stat(s.statistic))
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
    return {"hits": [h1, h2], "n": [n1, n2], "want": want(h1 / n1 - h2 / n2, ci, p, z)}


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
        pairs("line", x30, [2 + 0.7 * v + r.gauss(0, 4) for v in x30]),
        pairs("falling", x30, [90 - 0.9 * v + r.gauss(0, 9) for v in x30], "less", 0.9),
        pairs("ties", x := draw(60, 5, 2, 0), [v + round(r.gauss(0.4, 1)) for v in x]),
        pairs("ties greater", x, [v + round(r.gauss(0.4, 1)) for v in x], "greater"),
    ],
    "shares": [share(h, n, p, t) for h, n, p, t in ((7, 10, 0.5, "two_sided"), (0, 12, 0.2, "two_sided"), (3, 15, 0.1, "greater"), (40, 200, 0.27, "less"), (560, 1000, 0.5, "two_sided"), (12, 12, 0.9, "two_sided"), (2, 40, 0.15, "two_sided"))],
    "two_shares": [shares(30, 100, 45, 110), shares(1, 20, 9, 22), shares(0, 15, 5, 15)],
    "ps": ps,
    "adjusted": [[float(v) for v in multipletests(ps, method=k)[1]] for k in ("bonferroni", "holm", "fdr_bh")],
}
path = ROOT / "lib" / "answers_tests.blood"
text = json.dumps(data, separators=(",", ":"), default=float).replace("NaN", "null")
path.write_text(f'/// Written by tools/update_test_answers.py.\nnamespace bstats\n\npriv const ANSWERS: str = r#"{text}"#\n')
print(f"{path.relative_to(ROOT)}: {len(text)} characters")
