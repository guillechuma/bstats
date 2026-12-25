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


def binomial(n, p, k):
    term = lambda j: m.binomial(n, j) * p**j * (1 - p) ** (n - j)
    return term(k), m.fsum(term(j) for j in range(0, k + 1)), m.fsum(term(j) for j in range(k + 1, n + 1))


def poisson(mean, k):
    return m.exp(-mean + k * m.log(mean) - m.loggamma(k + 1)), *reversed(gamma(m.mpf(k + 1), mean))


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
path = ROOT / "lib" / "dist_answers_tests.blood"
path.write_text("\n".join(out).rstrip() + "\n")
print(f"{sum(len(r) for r in tables.values())} rows in {path.relative_to(ROOT)}")
