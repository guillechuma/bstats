# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Writes lib/dist_answers_tests.blood: distributions at many points, worked out with 340 digits.

    uv run tools/update_dist_answers.py

The tests compare with the committed file, so running them needs neither Python nor this script.
"""
import multiprocessing
import pathlib
import random
import mpmath as m

# Enough that 1 minus a side still has all its digits when the other side is 1e-290.
m.mp.dps = 340
ROOT = pathlib.Path(__file__).resolve().parent.parent


def num(x):
    s = repr(float(x))
    mantissa, _, power = s.partition("e")
    mantissa = mantissa if "." in mantissa else mantissa + ".0"
    return mantissa + (f"e{int(power)}" if power else "")


def series(ratio):
    """1 + r(0) + r(0)r(1) + ..., for positive ratios that end up below 1."""
    term, total, n = m.mpf(1), m.mpf(1), 0
    while True:
        r = ratio(n)
        term, n = term * r, n + 1
        total += term
        if r < 0.999999 and term < total * m.mpf(10) ** -m.mp.dps:
            return total


def beta(a, b, x):
    """Both sides. Only positive numbers are added up, on the side where each is at most about half the one before."""
    if x > 0.5:
        return beta(b, a, 1 - x)[::-1]
    front = m.exp(a * m.log(x) + b * m.log(1 - x) + m.loggamma(a + b) - m.loggamma(a + 1) - m.loggamma(b))
    lower = front * series(lambda n: x * (a + b + n) / (a + 1 + n))
    return lower, 1 - lower


def gamma(a, x):
    lower = m.exp(a * m.log(x) - x - m.loggamma(a + 1)) * series(lambda n: x / (a + 1 + n))
    return lower, 1 - lower


def normal(x):
    return m.exp(-x * x / 2) / m.sqrt(2 * m.pi), m.erfc(-x / m.sqrt(2)) / 2, m.erfc(x / m.sqrt(2)) / 2


def student(v, t):
    pdf = m.exp(m.loggamma((v + 1) / 2) - m.loggamma(v / 2) - (v + 1) / 2 * m.log(1 + t * t / v)) / m.sqrt(v * m.pi)
    out = beta(v / 2, m.mpf(1) / 2, v / (v + t * t))[0] / 2
    return (pdf, 1 - out, out) if t > 0 else (pdf, out, 1 - out)


def chi(v, x):
    pdf = m.exp((v / 2 - 1) * m.log(x) - x / 2 - v / 2 * m.log(2) - m.loggamma(v / 2))
    return (pdf, *gamma(v / 2, x / 2))


def beta_all(a, b, x):
    return (m.exp((a - 1) * m.log(x) + (b - 1) * m.log(1 - x) - (m.loggamma(a) + m.loggamma(b) - m.loggamma(a + b))), *beta(a, b, x))


def fisher(a, b, x):
    y = a * x / (a * x + b)
    slope = a * b / (a * x + b) ** 2
    pdf, lower, upper = beta_all(a / 2, b / 2, y)
    return pdf * slope, lower, upper


def noncentral_t(v, shift, t):
    """The usual series of beta probabilities. For t below 0 it is turned around, so that it adds up the right side."""
    if t < 0:
        pdf, lower, upper = noncentral_t(v, -shift, -t)
        return pdf, upper, lower
    with m.workdps(150):
        half, y = shift * shift / 2, v / (v + t * t)
        above, slope, j = m.mpf(0), m.mpf(0), 0
        while True:
            for a, w in ((j + m.mpf(1) / 2, half**j / m.factorial(j)), (m.mpf(j + 1), shift / m.sqrt(2) * half**j / m.gamma(j + m.mpf(3) / 2))):
                w = w * m.exp(-half) / 2
                density, lower, _ = beta_all(v / 2, a, y)
                above += w * lower
                # How fast v / (v + t^2) falls as t rises.
                slope += w * density * 2 * t * v / (v + t * t) ** 2
            j += 1
            if j > half and abs(w) < m.mpf(10) ** -140:
                break
        return slope, 1 - above, above


def noncentral_f(a, b, shift, x):
    with m.workdps(150):
        half, y = shift / 2, a * x / (a * x + b)
        out, j = [m.mpf(0)] * 3, 0
        while True:
            w = m.exp(-half) * half**j / m.factorial(j)
            pdf, lower, upper = beta_all(a / 2 + j, b / 2, y)
            out = [o + w * v for o, v in zip(out, (pdf * a * b / (a * x + b) ** 2, lower, upper))]
            j += 1
            if j > half and w < m.mpf(10) ** -140:
                return tuple(out)


def wide_gamma(a, z):
    """For a shape too large for the series: the density around x, which is nearly normal there, added up by integration."""
    x = F(float(a) + float(z) * float(a) ** 0.5)
    with m.workdps(50):
        a, sd = +a, m.sqrt(a)
        top = m.exp((a - 1) * m.log(x) - x - m.loggamma(a))
        beside = lambda u: m.exp((a - 1) * m.log1p(sd * u / x) - sd * u)
        above, below = (sd * top * m.quad(lambda u: beside(side * u), [0, 0.1, 0.3, 1, 3, 6, 12, 20, 30]) for side in (1, -1))
        assert abs(above + below - 1) < 1e-25, above + below - 1
        return top, below, above


def wide_beta(a, b, x):
    with m.workdps(60):
        a, b, x = +a, +b, +x
        y, sd = 1 - x, m.sqrt(a * b / (a + b) ** 3)
        top = m.exp((a - 1) * m.log(x) + (b - 1) * m.log(y) + m.loggamma(a + b) - m.loggamma(a) - m.loggamma(b))
        beside = lambda u: m.exp((a - 1) * m.log1p(sd * u / x) + (b - 1) * m.log1p(-sd * u / y))
        above, below = (sd * top * m.quad(lambda u: beside(side * u), [0, 0.1, 0.3, 1, 3, 6, 12, 20, 30]) for side in (1, -1))
        assert abs(above + below - 1) < 1e-25, above + below - 1
        return top, below, above


def binomial(n, p, k):
    term = lambda j: m.binomial(n, j) * p**j * (1 - p) ** (n - j)
    return term(k), m.fsum(term(j) for j in range(0, k + 1)), m.fsum(term(j) for j in range(k + 1, n + 1))


def poisson(mean, k):
    return m.exp(-mean + k * m.log(mean) - m.loggamma(k + 1)), *reversed(gamma(m.mpf(k + 1), mean))


def uniform(a, b, x):
    return 1 / (b - a), (x - a) / (b - a), (b - x) / (b - a)


def weibull(k, scale, x):
    left = m.exp(-((x / scale) ** k))
    return k / scale * (x / scale) ** (k - 1) * left, 1 - left, left


def log_normal(mean, sd, x):
    pdf, lower, upper = normal((m.log(x) - mean) / sd)
    return pdf / (sd * x), lower, upper


def gamma_all(a, scale, x):
    return m.exp((a - 1) * m.log(x / scale) - x / scale - m.loggamma(a)) / scale, *gamma(a, x / scale)


def negative_binomial(r, p, k):
    term = lambda j: m.exp(m.loggamma(j + r) - m.loggamma(r) - m.loggamma(j + 1) + r * m.log(p) + j * m.log(1 - p))
    lower = m.fsum(term(j) for j in range(k + 1))
    return term(k), lower, 1 - lower


def hyper(marked, others, taken, k):
    term = lambda j: m.binomial(marked, j) * m.binomial(others, taken - j) / m.binomial(marked + others, taken)
    return term(k), m.fsum(term(j) for j in range(k + 1)), m.fsum(term(j) for j in range(k + 1, min(marked, taken) + 1))


def moments_of(density, *edges):
    """Mean and variance by integrating, not by their formulas."""
    with m.workdps(30):
        whole, first = (m.quad(lambda x: x**i * density(x), edges) for i in (0, 1))
        assert abs(whole - 1) < 1e-20, whole
        return first, m.quad(lambda x: (x - first) ** 2 * density(x), edges)


def moments_from_spreads(v, power):
    """The mean of a power of a chi-squared value divided by its degrees of freedom."""
    with m.workdps(30):
        # On the scale of x^4, where the density has no spike at 0.
        return m.quad(lambda u: 4 * u**3 * (u**4 / v) ** power * chi(v, u**4)[0], [0] + [(v * F(c)) ** F(0.25) for c in (0.1, 0.5, 1, 2, 5, 20, 100, 500)])


def shifted_t_moments(v, shift):
    one, two = shift * moments_from_spreads(v, -0.5), (1 + shift**2) * moments_from_spreads(v, -1)
    return one, two - one**2


def shifted_f_moments(a, b, shift):
    one = (a + shift) / a * moments_from_spreads(b, -1)
    return one, (2 * (a + 2 * shift) + (a + shift) ** 2) / a**2 * moments_from_spreads(b, -2) - one**2


def count_moments(term, most):
    terms = [(j, term(j)) for j in range(most)]
    first = m.fsum(j * t for j, t in terms)
    return first, m.fsum((j - first) ** 2 * t for j, t in terms)


def count_quantile(both, p):
    """The first number with at least p at or below it, by looking at all of them."""
    k = 0
    while both(k)[1] < p:
        k += 1
    return k


def fits(xs):
    """The most likely parameters of each distribution, the log of the likelihood, and the largest gap."""
    with m.workdps(40):
        n, xs = len(xs), sorted(F(x) for x in xs)
        mean, middle = m.fsum(xs) / n, m.fsum(m.log(x) for x in xs) / n
        sd = m.sqrt(m.fsum((x - mean) ** 2 for x in xs) / n)
        sd_log = m.sqrt(m.fsum((m.log(x) - middle) ** 2 for x in xs) / n)
        shape = root(lambda k: m.log(k) - m.digamma(k) - m.log(mean) + middle)
        worn = root(lambda k: 1 / k + middle - m.fsum(x**k * m.log(x) for x in xs) / m.fsum(x**k for x in xs))
        found = {
            "normal": ((mean, sd), lambda x: [v / (sd if i == 0 else 1) for i, v in enumerate(normal((x - mean) / sd))]),
            "log-normal": ((middle, sd_log), lambda x: log_normal(middle, sd_log, x)),
            "exponential": ((mean, F(0)), lambda x: weibull(F(1), mean, x)),
            "gamma": ((shape, mean / shape), lambda x: gamma_all(shape, mean / shape, x)),
        }
        scale = (m.fsum(x**worn for x in xs) / n) ** (1 / worn)
        found["weibull"] = ((worn, scale), lambda x: weibull(worn, scale, x))
        return {k: (*p, m.fsum(m.log(f(x)[0]) for x in xs), max(max(abs(f(x)[1] - F(sum(v < x for v in xs)) / n), abs(f(x)[1] - F(sum(v <= x for v in xs)) / n)) for x in xs)) for k, (p, f) in found.items()}


def count_fits(ks):
    with m.workdps(40):
        n, mean = len(ks), F(sum(ks)) / len(ks)
        found = {"poisson": ((mean, F(0)), lambda k: poisson(mean, k)), "geometric": ((1 / (1 + mean), F(0)), lambda k: negative_binomial(F(1), 1 / (1 + mean), k))}
        if sum((k - mean) ** 2 for k in ks) / n > mean:
            r = root(lambda r: -m.fsum(m.digamma(k + r) - m.digamma(r) + m.log(r / (r + mean)) for k in ks))
            found["negative-binomial"] = ((r, r / (r + mean)), lambda k: negative_binomial(r, r / (r + mean), k))
        return {name: (*p, m.fsum(m.log(f(k)[0]) for k in ks), max(abs(f(k)[1] - F(sum(v <= k for v in ks)) / n) for k in range(max(ks) + 2))) for name, (p, f) in found.items()}


def root(f):
    """Where a function that starts above 0 and falls passes it, or one that starts below and rises."""
    low, high = m.mpf(2) ** -30, m.mpf(2) ** 30
    start = f(low) > 0
    assert (f(high) > 0) != start
    for _ in range(160):
        mid = m.sqrt(low * high)
        low, high = (mid, high) if (f(mid) > 0) == start else (low, mid)
    return low


def spread_out(f, points):
    """The slow ones, over a few processes. They start as copies of this one, so they have the same precision."""
    with multiprocessing.get_context("fork").Pool(min(8, multiprocessing.cpu_count())) as pool:
        return list(zip(points, pool.starmap(f, [[m.mpf(v) for v in p] for p in points], chunksize=1)))


F = m.mpf
tables = {
    "NORMAL": [((x,), normal(F(x))) for x in (-37.0, -20.0, -8.0, -2.5, -0.1, 0.0, 0.5, 1.96, 6.0, 15.0, 38.0)],
    "STUDENT": [((v, t), student(F(v), F(t))) for v in (0.5, 1.0, 2.0, 3.7, 10.0, 41.3, 500.0, 1e6) for t in (-300.0, -12.0, -2.0, -0.01, 0.7, 2.2, 5.0, 40.0)],
    "CHI": [((v, x), chi(F(v), F(x))) for v in (0.3, 1.0, 2.0, 5.0, 33.3, 400.0, 20000.0) for x in (0.001, 0.4, 3.0, 9.5, 40.0, 390.0, 700.0, 20100.0)],
    "BETA": [((a, b, x), beta_all(F(a), F(b), F(x))) for a, b in ((0.2, 0.3), (0.5, 0.5), (1.0, 3.0), (2.5, 0.5), (12.0, 7.0), (50.0, 0.5), (500.0, 300.0), (3000.0, 9000.0)) for x in (0.015625, 0.25, 0.625, 0.984375)],
    "FISHER": [((a, b, x), fisher(F(a), F(b), F(x))) for a, b in ((1.0, 1.0), (1.0, 30.0), (3.0, 12.5), (10.0, 4.0), (60.0, 200.0)) for x in (0.01, 0.8, 1.7, 6.0, 90.0)],
    "SHIFTED_T": spread_out(noncentral_t, [(v, s, t) for v, s in ((1.0, 0.5), (3.0, -2.0), (9.0, 2.5), (62.0, 2.8), (62.0, 9.0), (4000.0, 3.0)) for t in (-6.0, -1.5, 0.3, 2.0, 4.5, 12.0)] + [(v, s, t) for v, s in ((1.0, 0.75), (1.0, 30.0), (2.0, -1.5), (3.0, 0.5)) for t in (-40.0, 1414.2, 636619.25, 1e8) if s < 30.0 or t > 0.0]),
    "SHIFTED_F": spread_out(noncentral_f, [(a, b, s, x) for a, b, s in ((1.0, 20.0, 3.0), (2.0, 57.0, 10.0), (4.0, 12.5, 0.2), (3.0, 400.0, 90.0)) for x in (0.05, 0.9, 3.2, 11.0, 45.0)]),
    "BINOMIAL": [((n, p, k), binomial(n, F(p), k)) for n, p, k in ((1, 0.5, 0), (10, 0.5, 5), (10, 0.03, 4), (10, 0.03, 10), (60, 0.875, 40), (344, 0.4, 0), (344, 0.4, 120), (2000, 0.001, 9), (2000, 0.5, 1200))],
    "POISSON": [((mean, k), poisson(F(mean), k)) for mean, k in ((0.1, 0), (0.1, 6), (4.0, 4), (30.0, 60), (1000.0, 900), (1000.0, 1100))],
    "UNIFORM": [((a, b, x), uniform(F(a), F(b), F(x))) for a, b in ((0.0, 1.0), (-3.0, 5.5)) for x in (0.001, 0.4, 0.999)],
    "WEIBULL": [((k, s, x), weibull(F(k), F(s), F(x))) for k, s in ((0.4, 1.0), (1.0, 2.5), (1.7, 30.0), (12.0, 5.0)) for x in (0.01, 0.9, 4.0, 6.5, 80.0)],
    "LOG_NORMAL": [((a, b, x), log_normal(F(a), F(b), F(x))) for a, b in ((0.0, 1.0), (3.0, 0.25), (-2.0, 2.0)) for x in (0.001, 0.8, 5.0, 25.0, 900.0)],
    "GEOMETRIC": [((p, k), negative_binomial(F(1), F(p), k)) for p, k in ((0.5, 0), (0.5, 4), (0.03, 60), (0.001, 2000), (0.9, 30))],
    "NEGATIVE_BINOMIAL": [((r, p, k), negative_binomial(F(r), F(p), k)) for r, p, k in ((0.3, 0.1, 0), (0.3, 0.1, 25), (3.0, 0.5, 2), (12.5, 0.2, 40), (12.5, 0.2, 200), (400.0, 0.75, 130))],
    "WIDE": spread_out(wide_gamma, [(a, z) for a in (1048576000.0, 1e12, 1e15) for z in (-9.0, -1.0, 0.0, 2.0, 12.0)]),
    "WIDE_BETA": spread_out(wide_beta, [(a, b, a / (a + b) + z * (a * b / (a + b) ** 3) ** 0.5) for a, b in ((1e8, 2100.5), (1e11, 187910.0), (1e12, 1e12), (3e11, 1e9), (5000.0, 1e10)) for z in (-3.0, 0.5, 2.0)]),
    # The log of the gamma function, of the beta function, and nothing.
    "LOGS": [((a, b), (m.loggamma(F(a)), m.loggamma(F(a)) + m.loggamma(F(b)) - m.loggamma(F(a) + F(b)), 0)) for a, b in ((0.001, 0.5), (0.1, 3.0), (0.5, 0.5), (3.3, 10.5), (10.5, 1234.5), (1e8, 0.5), (1e5, 1e5))],
}

out = ["/// Written by tools/update_dist_answers.py. Each row has the inputs, then the density and both tails.", "namespace bstats.dist", ""]
for name, rows in tables.items():
    # Below 1e-290 a double starts to lose digits, so there is nothing to compare. Counts can be 0 exactly.
    exact = name in ("BINOMIAL", "LOGS")
    kept = [(i, a) for i, a in rows if all(abs(v) > 1e-290 or (exact and v == 0) for v in a)]
    width = len(kept[0][0]) + 3
    out.append(f"priv const {name}: [({', '.join(['f64'] * width)}); {len(kept)}] = [")
    out += [f"    ({', '.join(num(v) for v in (*i, *a))})" for i, a in kept]
    out += ["]", ""]

work = []


def later(f, *of):
    """Puts slow work on a list. It is all done at once, and until then this stands for the answer."""
    work.append((f, of))
    return len(work) - 1


def half(f, *of):
    return later(moments_of, lambda x: f(*map(F, of), x)[0], 0, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 80, 200, 600, 2000)


def rounded(xs): return [round(x, 3) for x in xs]


def do(i): return work[i][0](*work[i][1])


moments = {
    "normal": [((3.0, 0.5), later(moments_of, lambda x: normal((x - 3) * 2)[0] * 2, *[3 + F(v) / 2 for v in (-14, -6, -3, -1, 0, 1, 3, 6, 14)]))],
    "t": [((v, 0.0), later(shifted_t_moments, F(v), F(0))) for v in (2.5, 9.0, 300.0)],
    "chi-squared": [((4.0, 0.0), half(chi, 4.0)), ((33.5, 0.0), half(chi, 33.5))],
    "gamma": [((2.5, 3.0), half(gamma_all, 2.5, 3.0))],
    "beta": [((a, b), later(moments_of, lambda x, a=a, b=b: beta_all(F(a), F(b), x)[0], 0, 0.25, 0.5, 0.75, 1)) for a, b in ((2.0, 7.0), (12.5, 3.0))],
    "f": [((a, b), later(shifted_f_moments, F(a), F(b), F(0))) for a, b in ((3.0, 20.0), (12.0, 7.5))],
    "shifted t": [((v, s), later(shifted_t_moments, F(v), F(s))) for v, s in ((5.0, 1.0), (30.0, -3.0))],
    "shifted f": [((5.0, 20.0), later(shifted_f_moments, F(5), F(20), F(8)))],
    "uniform": [((-3.0, 5.5), later(moments_of, lambda x: 1 / F(8.5), -3, 5.5))],
    "exponential": [((2.5, 0.0), half(weibull, 1.0, 2.5))],
    "weibull": [((k, s), later(moments_of, lambda x, k=k, s=s: weibull(F(k), F(s), x)[0], *[s * F(v) for v in at])) for k, s, at in ((1.7, 30.0, (0, .1, .5, 1, 2, 5, 20)), (3.0, 1.0, (0, .5, 1, 2, 5)), (40.0, 5.0, (0, .6, .8, .9, 1, 1.05, 1.1, 1.2, 1.5)), (900.0, 5.0, (0.93, .97, .98, .99, 1, 1.003, 1.006, 1.01, 1.02)))],
    "log-normal": [((3.0, 0.25), later(moments_of, lambda x: log_normal(F(3), F(0.25), x)[0], *[m.exp(3 + F(v) / 4) for v in (-20, -8, -4, -2, 0, 2, 4, 8, 12, 20)]))],
    "binomial": [((60.0, 0.875), later(count_moments, lambda j: binomial(60, F(0.875), j)[0], 61))],
    "poisson": [((4.0, 0.0), later(count_moments, lambda j: poisson(F(4), j)[0], 150))],
    "geometric": [((0.5, 0.0), later(count_moments, lambda j: F(0.5) * F(0.5) ** j, 400))],
    "negative binomial": [((12.5, 0.75), later(count_moments, lambda j: negative_binomial(F(12.5), F(0.75), j)[0], 200))],
    "hypergeometric": [((10.0, 8.0), later(count_moments, lambda j: hyper(10, 7, 8, j)[0], 9))],
}
counts = [
    *[("binomial", n, p, lambda k, n=n, p=p: binomial(n, F(p), k)) for n, p in ((10, 0.3), (500, 0.02))],
    *[("poisson", v, 0.0, lambda k, v=v: poisson(F(v), k)) for v in (0.5, 12.0, 150.0)],
    *[("geometric", v, 0.0, lambda k, v=v: negative_binomial(F(1), F(v), k)) for v in (0.5, 0.0625)],
    *[("negative binomial", r, p, lambda k, r=r, p=p: negative_binomial(F(r), F(p), k)) for r, p in ((0.3, 0.1), (12.5, 0.25))],
    ("hypergeometric", 10, 8, lambda k: hyper(10, 7, 8, k)),
]
quantiles = [(name, a, b, p, later(count_quantile, f, F(p))) for name, a, b, f in counts for p in (0.001, 0.05, 0.5, 0.9, 0.99999)]
r = random.Random(7)
lists = [rounded(r.gammavariate(2, 5) + 0.01 for _ in range(12)), rounded(r.gauss(400, 9) for _ in range(12)), rounded(r.lognormvariate(1, 1.4) for _ in range(12)), [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0, 8.0, 0.5, 40.0]]
tallies = [[0, 0, 1, 0, 3, 7, 0, 2, 12, 1, 0, 4], [3, 5, 4, 4, 2, 6, 5, 3, 4, 5, 2, 4], [120, 80, 95, 143, 61, 200, 77, 99, 105, 130, 88, 91], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 900]]
fitted = {"FITS": [(xs, later(fits, xs)) for xs in lists], "COUNT_FITS": [(xs, later(count_fits, xs)) for xs in tallies]}
# The processes start as copies of this one, so they know the list and have the same precision.
with multiprocessing.get_context("fork").Pool(min(8, multiprocessing.cpu_count())) as pool:
    done = pool.map(do, range(len(work)), chunksize=1)

rows = [f'("{k}", {", ".join(num(v) for v in (*i, *done[a]))})' for k, found in moments.items() for i, a in found]
out += ["/// A name, two parameters, and the mean and variance by integrating or adding up.", f"priv const MOMENTS: [(str, f64, f64, f64, f64); {len(rows)}] = [", *["    " + v for v in rows], "]", ""]
rows = [f'("{k}", {num(a)}, {num(b)}, {num(p)}, {done[q]})' for k, a, b, p, q in quantiles]
out += ["/// A name, two parameters, a probability, and the quantile.", f"priv const QUANTILES: [(str, f64, f64, f64, u64); {len(rows)}] = [", *["    " + v for v in rows], "]", ""]
for name, found in fitted.items():
    rows = [f'("{k}", [{", ".join(num(x) for x in xs)}], {", ".join(num(v) for v in a)})' for xs, i in found for k, a in done[i].items()]
    out += ["/// A name, the data, two parameters, the log of the likelihood and the gap.", f"priv const {name}: [(str, [f64; 12], f64, f64, f64, f64); {len(rows)}] = [", *["    " + v for v in rows], "]", ""]
path = ROOT / "lib" / "dist_answers_tests.blood"
path.write_text("\n".join(out).rstrip() + "\n")
print(f"{sum(len(r) for r in tables.values())} rows in {path.relative_to(ROOT)}")
