"""Posteriors and Bayes factors from their definitions: priors times likelihoods, integrated with many digits.

The library blends t-distributions over the size of a difference. Here the spread and the true value are integrated
instead, so the two share no formula.
"""
import math
import mpmath as mp, numpy as np
from scipy import special, stats
from fractions import Fraction
from math import comb

L = np.longdouble
mp.mp.dps = 30


def moments(xs):
    xs = [mp.mpf(x) for x in xs]
    m = mp.fsum(xs) / len(xs)
    return len(xs), m, mp.fsum((x - m) ** 2 for x in xs)


def distance(a, b=None, against=0):
    """How far apart, how many values that is worth, the squares inside, and degrees of freedom."""
    n, m, s = moments(a)
    if b is None: return m - mp.mpf(against), mp.mpf(n), s, n - 1
    k, l, t = moments(b)
    return m - l - mp.mpf(against), mp.mpf(n * k) / (n + k), s + t, n + k - 2


def pieces(points): return sorted(set(points))


NODES, WEIGHTS = np.polynomial.legendre.leggauss(24)


def cauchy(d, width):
    """With a Cauchy prior: the log of the Bayes factor, and a function for the probabilities below and above a value. The
    integral over the log of the precision has steps that grow outward, and the one over the true value goes from point to point."""
    value, weight, squares, df = (L(mp.nstr(mp.mpf(x), 25)) for x in d)
    r, top, spot = L(str(width)), (df + 1) / 2, 1 / np.sqrt(df + 1)
    u = np.arange(-float(np.arcsinh(90 / spot)), float(np.arcsinh(10 / spot)), 0.04, dtype=L)
    grid, step, usual = spot * np.sinh(u), np.log(spot * np.cosh(u) * L("0.04")), np.log(df / squares)

    def over_spreads(off, prior):
        """The log of the likelihood when the true value is `off` away from the one seen, over every precision around the likeliest one."""
        inside = squares + weight * off ** 2
        w = np.log((df + 1) / inside) + grid
        return top * (w - usual) - np.exp(w) * inside / 2 + df / 2 + step + prior(np.exp(-w / 2))

    none = lse(over_spreads(value, lambda sigma: 0))
    se, unit = np.sqrt(squares / df / weight), r * np.sqrt(squares / df)
    far = [L(2) ** k for k in range(-3, 45)]
    places = np.unique(np.array([value, L(0), *(value + s * k * se for k in far for s in (-1, 1)), *(s * k * unit for k in far for s in (-1, 1))], L))

    def areas(ends):
        """The log of the area between each two of these."""
        out = []
        for low, high in zip(ends[:-1], ends[1:]):
            half = (high - low) / 2
            mu = ((high + low) / 2 + half * NODES.astype(L))[:, None]
            out.append(lse(over_spreads(value - mu, lambda sigma: -np.log(L(np.pi) * r * sigma * (1 + (mu / (r * sigma)) ** 2))) + np.log(half * WEIGHTS.astype(L))[:, None]))
        return np.array(out)

    parts = areas(places)
    whole = lse(parts)

    def tails(x):
        x = min(max(L(x), places[0]), places[-1])
        k = min(int(np.searchsorted(places, x, "right")) - 1, len(parts) - 1)
        low = [areas([places[k], x])] if x > places[k] else []
        high = [areas([x, places[k + 1]])] if x < places[k + 1] else []
        side = lambda *logs: float(np.exp(lse(np.concatenate(logs)) - whole)) if sum(map(len, logs)) else 0.0
        return side(parts[:k], *low), side(*high, parts[k + 1:])

    # np.pi has 16 digits, so that is what the factor has.
    return float(whole - none), tails


def lse(logs):
    most = logs.max()
    return most + np.log(np.exp(logs - most).sum())


def t_tail(x, df):
    x, df = mp.mpf(x), mp.mpf(df)
    half = mp.betainc(df / 2, mp.mpf(1) / 2, 0, df / (df + x * x), regularized=True) / 2
    return half if x > 0 else 1 - half


def t_dense(x, df): return mp.gamma((df + 1) / mp.mpf(2)) / mp.gamma(df / mp.mpf(2)) / mp.sqrt(df * mp.pi) * (1 + x * x / df) ** (-(df + 1) / mp.mpf(2))


def flat(a, b=None):
    """With a flat prior: the same function. Two groups each have their own spread."""
    n, m, s = moments(a)
    se = mp.sqrt(s / (n - 1) / n)
    if b is None: return lambda x: (t_tail(-(mp.mpf(x) - m) / se, n - 1), t_tail((mp.mpf(x) - m) / se, n - 1))
    k, l, u = moments(b)
    other = mp.sqrt(u / (k - 1) / k)

    def tails(x):
        off = mp.mpf(x) - (m - l)
        def side(sign):
            # Over the asinh of where the second mean is.
            def f(w):
                z = mp.sinh(w)
                return t_dense(z, k - 1) * mp.cosh(w) * t_tail(sign * (off + other * z) / se, n - 1)
            middle = mp.asinh(-off / other)
            return mp.quad(f, pieces([-80, -40, -20, -10, -5, -2, -1, -.3, 0, .3, 1, 2, 5, 10, 20, 40, 80] + [middle + j for j in (-1, -.3, -.1, 0, .1, .3, 1)]))
        return side(-1), side(1)
    return tails


def beta_logs(a, b, x, y): return a * mp.log(x) + b * mp.log(y) - mp.log(mp.beta(a, b))


def share(hits, n, a, b, against):
    """The log of the Bayes factor for one proportion."""
    a, b, p = mp.mpf(a), mp.mpf(b), mp.mpf(against)
    return mp.log(mp.beta(a + hits, b + n - hits) / mp.beta(a, b)) - hits * mp.log(p) - (n - hits) * mp.log(1 - p)


def shares(h1, n1, h2, n2, a, b):
    """The log of the Bayes factor for two proportions rather than one."""
    a, b = mp.mpf(a), mp.mpf(b)
    B = lambda h, n: mp.beta(a + h, b + n - h)
    return mp.log(B(h1, n1) * B(h2, n2) / (B(h1 + h2, n1 + n2) * mp.beta(a, b)))


def apart(h1, n1, h2, n2, a, b, d):
    """The probability that the first proportion is more than `d` above the second."""
    a, b, d = mp.mpf(a), mp.mpf(b), mp.mpf(d)
    p, q, r, s = a + h1, b + n1 - h1, a + h2, b + n2 - h2
    if d == 0 and a == b == 1: return exact_above(int(p), int(q), int(r), int(s))
    low, high = max(mp.mpf(0), -d), min(mp.mpf(1), 1 - d)
    def f(x): return mp.exp((r - 1) * mp.log(x) + (s - 1) * mp.log(1 - x)) / mp.beta(r, s) * mp.betainc(p, q, min(x + d, 1), 1, regularized=True) if 0 < x < 1 else mp.mpf(0)
    m, w = r / (r + s), mp.sqrt(r * s / (r + s + 1)) / (r + s)
    k, v = p / (p + q) - d, mp.sqrt(p * q / (p + q + 1)) / (p + q)
    inside = [x for x in [m + j * w for j in (-12, -6, -3, -1, 0, 1, 3, 6, 12)] + [k + j * v for j in (-12, -6, -3, -1, 0, 1, 3, 6, 12)] if low < x < high]
    return mp.quad(f, [low, *pieces(inside), high]) + mp.betainc(r, s, 0, low, regularized=True)


def exact_above(p, q, r, s):
    """For whole numbers it is a finite sum of fractions (Evan Miller's formula, from the counts of a Polya urn)."""
    # P(A > B) = sum over i < p of B(r + i, q + s) / ((q + i) B(1 + i, q) B(r, s))
    beta = lambda x, y: Fraction(1, (x + y - 1) * comb(x + y - 2, x - 1))
    total = sum(beta(r + i, q + s) / ((q + i) * beta(1 + i, q) * beta(r, s)) for i in range(p))
    return mp.mpf(total.numerator) / total.denominator


def quantile(tails, p, at, step, inside):
    """Where the lower tail is `p`, by the secant method on the logs of the odds, going at most halfway to the ends."""
    def off(x):
        low, high = tails(x)
        return float(mp.log(low) - mp.log(high)) - float(mp.log(p) - mp.log(1 - p))
    x, y = float(at), float(at) + float(step)
    f, g = off(x), off(y)
    for _ in range(40):
        if g == f or abs(y - x) <= 1e-15 * abs(y): break
        move = -g * (y - x) / (g - f)
        x, f = y, g
        y += max((inside[0] - y) / 2, -4 * float(step), min(4 * float(step), (inside[1] - y) / 2, move))
        g = off(y)
    return y


def summary(tails, level, at, step, against=0, margin=None, inside=(-float("inf"), float("inf"))):
    """The median and the ends of the credible interval, and then the probabilities, as bstats orders them."""
    out = (1 - mp.mpf(str(level))) / 2
    around = [quantile(tails, p, at, step, inside) for p in (mp.mpf(1) / 2, out, 1 - out)]
    below, above = tails(against)
    near = []
    if margin is not None:
        (low, _), (_, high) = tails(against - margin), tails(against + margin)
        near = [float(1 - mp.mpf(low) - mp.mpf(high)), float(high), float(low)]
    return [*around, float(above), float(below), *near]


def mean_case(name, a, b=None, width=None, level=0.95, against=0.0, margin=1.0):
    d = distance(a, b, against)
    se = mp.sqrt(d[2] / d[3] / d[1])
    factor, tails = cauchy(d, width) if width else (None, flat(a, b))
    at = d[0] if width else d[0] + mp.mpf(against)
    shift = against if width else 0.0
    around = summary(tails, level, at, se, 0.0 if width else against, margin)
    return {"name": name, "a": a, "b": b or [], "width": width, "level": level, "against": against, "margin": margin, "factor": factor, "want": [v + shift if i < 3 else v for i, v in enumerate(around)]}


def share_case(hits, prior=(1.0, 1.0), level=0.95, against=None, margin=0.05):
    """`hits` is one count out of how many, or two."""
    a, b = map(mp.mpf, prior)
    h, n = hits[:2]
    p, q = a + h, b + n - h
    if len(hits) == 2:
        tails = lambda x: tuple(mp.betainc(p, q, *ends, regularized=True) for ends in ((0, x), (x, 1)))
        factor, at, zero = share(h, n, a, b, against), p / (p + q), against
    else:
        # The step has to stay inside, so it is small.
        tails = lambda x: (apart(*hits[2:], *hits[:2], a, b, -mp.mpf(x)), apart(*hits, a, b, mp.mpf(x)))
        factor, at, zero = shares(*hits, a, b), p / (p + q) - (a + hits[2]) / (a + b + hits[3]), 0.0
    step = min(mp.sqrt(sum(x * y / (x + y) ** 2 / (x + y + 1) for x, y in ([(p, q)] if len(hits) == 2 else [(p, q), (a + hits[2], b + hits[3] - hits[2])]))), (1 - abs(at)) / 5, at / 5 if len(hits) == 2 else 1)
    return {"hits": list(hits), "prior": list(prior), "level": level, "against": against, "margin": margin, "factor": float(factor), "want": summary(tails, level, at, step, zero, margin, (0 if len(hits) == 2 else -1, 1))}


def beta_sides(a, b): return lambda x: (float(special.betainc(a, b, min(max(x, 0), 1))), float(special.betaincc(a, b, min(max(x, 0), 1))))


# ---- The same with 16 digits, fast enough for many random cases

def panels(points, low, high):
    ends = np.array(sorted({low, high, *(float(p) for p in points if low < p < high)}))
    half = (ends[1:] - ends[:-1]) / 2
    return (half * NODES[:, None] + (ends[1:] + ends[:-1]) / 2).ravel(), (half * WEIGHTS[:, None]).ravel()


def around(middle, width): return [middle + s * width * k for k in (0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 17, 25, 40) for s in (-1, 1)]


def fast_apart(p, q, r, s, d):
    """The probability that one proportion is more than `d` above another, for their two beta distributions. Each half is over the
    log of the distance to its end, because the density can go up without limit there."""
    low, high = max(0.0, -d), min(1.0, 1 - d)
    room, spread = high - low, lambda a, b: math.sqrt(a * b / (a + b + 1)) / (a + b)
    points = [x for x in around(r / (r + s), spread(r, s)) + around(p / (p + q) - d, spread(p, q)) + list(np.linspace(low, high, 100)[1:-1])]
    total = float(special.betainc(r, s, low))
    for left in (True, False):
        near = [math.log(x - low if left else high - x) for x in points if low < x < high and (x - low <= room / 2 if left else high - x < room / 2)]
        u, w = panels(near + list(np.linspace(-700, math.log(room / 2), 150)), -700.0, math.log(room / 2))
        gap = np.exp(u)
        x, y = (low + gap, (1 - low) - gap) if left else (high - gap, (1 - high) + gap)
        up, down = x + d, y - d
        if not left and d >= 0: down = gap
        if left and d < 0: up = gap
        dense = np.where(x < 0.5, stats.beta.pdf(x, r, s), stats.beta.pdf(y, s, r))
        tail = np.where(up < 0.5, special.betaincc(p, q, np.clip(up, 0, 1)), special.betainc(q, p, np.clip(down, 0, 1)))
        total += float((w * gap * dense * tail).sum())
    return total


def fast_flat(a, b):
    """The probabilities below and above a difference between means whose groups each have their own spread."""
    (n, m, s), (k, l, u) = ((len(v), moments(v)[1], float(moments(v)[2])) for v in (a, b))
    x, y, middle = math.sqrt(s / (n - 1) / n), math.sqrt(u / (k - 1) / k), float(m - l)
    if x > y: x, y, n, k, middle = y, x, k, n, -middle
    flipped = float(m - l) != middle
    def tails(at):
        off = (-at if flipped else at) - middle
        points = [math.asinh(v) for v in around(0, 1) + (around(off / x, y / x) if x else [])] + list(np.linspace(-60, 60, 400))
        z, w = panels(points, -60, 60)
        # The mean with the smaller error is `x sinh(z)` off, and the other one has to make up for the rest.
        dense = w * stats.t.pdf(np.sinh(z), n - 1) * np.cosh(z)
        rest = (off - x * np.sinh(z)) / y
        out = float((dense * stats.t.cdf(rest, k - 1)).sum()), float((dense * stats.t.sf(rest, k - 1)).sum())
        return out[::-1] if flipped else out
    return tails


def corrected(tails, at, p, step):
    """The place where the lower tail is `p`, for one that should be close to `at`."""
    (low, high), (more, _) = tails(at), tails(at + step)
    if abs(low - p) > 1e-4: return math.nan
    return at - ((low - p) if p <= .5 else (1 - p - high)) * step / (more - low)


def looked(mine, tails, level, against, margin, step):
    """What `summary` gives, for places close to the ones in `mine`."""
    out = (1 - level) / 2
    low, high = tails(against)
    (under, more), (less, over) = tails(against - margin), tails(against + margin)
    # From the side where both are smaller, which has more digits.
    near = less - under if less < more else more - over
    return dict(median=corrected(tails, mine["median"], .5, step), low=corrected(tails, mine["low"], out, step), high=corrected(tails, mine["high"], 1 - out, step), above=high, below=low, over=over, under=under, within=near)
