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


# With 24, probabilities below 1e-78 have as few as 3 digits.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(100)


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
            # Far from the middle, most of it is where both means are off, somewhere between 0 and `middle`.
            places = pieces([-80, -40, -20, -10, -5, -2, -1, -.3, 0, .3, 1, 2, 5, 10, 20, 40, 80] + [middle * j / 16 for j in range(1, 16)] + [middle + j for j in (-1, -.3, -.1, 0, .1, .3, 1)])
            # `quad` stops at an error of 1e-30, however small the answer is, so the highest place counts as 1.
            most = max(f(w) for w in places)
            return most * mp.quad(lambda w: f(w) / most, places)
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
        (low, more), (less, high) = tails(against - margin), tails(against + margin)
        # From the side where both are smaller, which has more digits.
        near = [float(mp.mpf(less) - mp.mpf(low) if less < more else mp.mpf(more) - mp.mpf(high)), float(high), float(low)]
    return [*around, float(above), float(below), *near]


def mean_case(name, a, b=None, width=None, level=0.95, against=0.0, margin=1.0):
    d = distance(a, b, against)
    se = mp.sqrt(d[2] / d[3] / d[1])
    factor, tails = cauchy(d, width) if width else (None, flat(a, b))
    at = d[0] if width else d[0] + mp.mpf(against)
    shift = against if width else 0.0
    # With a prior far narrower than the error, the answer is about as wide as the prior, and around 0.
    spread = width * mp.sqrt(d[2] / d[3]) if width else se
    step, at = (spread, 0.0) if spread < se / 100 else (se, at)
    around = summary(tails, level, at, step, 0.0 if width else against, margin)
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
    if abs(d) >= 1: return float(d < 0)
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


def looked(mine, tails, level, against, margin, step, share=0, number=float):
    """What `summary` gives, for places close to the ones in `mine`. Each is moved by `step`, or by `share` of itself when that is more: a ratio can go
    from thousandths to billions."""
    moved = lambda key, p: corrected(tails, mine[key], p, max(step, share * abs(mine[key])))
    out = (1 - level) / 2
    low, high = tails(against)
    if margin is None: return dict(median=moved("median", .5), low=moved("low", out), high=moved("high", 1 - out), above=high, below=low)
    # Far from 0 the two ends need a `number` with more digits than usual.
    (under, more), (less, over) = tails(number(against) - number(margin)), tails(number(against) + number(margin))
    # From the side where both are smaller, which has more digits.
    near = less - under if less < more else more - over
    return dict(median=moved("median", .5), low=moved("low", out), high=moved("high", 1 - out), above=high, below=low, over=over, under=under, within=near)


# ---- Correlations, slopes and rates

def correlation(xs, ys, width, L=L):
    """The log of the Bayes factor for any correlation rather than none, and a function for the probabilities below and above one. How likely a
    correlation is to be seen comes from Fisher's integral, and not from the series that the library has. `L` is the kind of number to use."""
    x, y = [mp.mpf(v) for v in xs], [mp.mpf(v) for v in ys]
    n, p, q = len(x), mp.fsum(x) / len(x), mp.fsum(y) / len(y)
    xx, yy, xy = mp.fsum((v - p) ** 2 for v in x), mp.fsum((v - q) ** 2 for v in y), mp.fsum((v - p) * (w - q) for v, w in zip(x, y))
    exact = xy / mp.sqrt(xx * yy)
    less, more = L(mp.nstr(1 - exact, 25)), L(mp.nstr(1 + exact, 25))
    a = 1 / L(str(width))
    # It is the same on both sides of 0, so equal steps from there on are right to the last digit.
    u = np.arange(0, 22, 0.1, dtype=L)
    ends = np.where(u == 0, L(0.5), L(1))

    def waiting(gap):
        """The log of the integral of (cosh w - c)^-(n - 1) over w from 0 on, where `gap` is 1 - c."""
        gap = np.atleast_1d(gap)[:, None]
        unit = np.sqrt(2 * gap / (n - 1))
        w = np.minimum(unit * np.sinh(u), 600)
        f = np.exp(-(n - 1) * np.log1p(2 * np.sinh(w / 2) ** 2 / gap)) * np.cosh(u) * ends
        return (np.log(f.sum(axis=1, keepdims=True)) + np.log(unit) - (n - 1) * np.log(gap))[:, 0]

    none = waiting(L(1))[0]
    prior = L(mp.nstr((2 * mp.mpf(str(a)) - 1) * mp.log(2) + mp.log(mp.beta(mp.mpf(str(a)), mp.mpf(str(a)))), 25))

    def height(z):
        up, down = 1 / (1 + np.exp(-2 * z)), 1 / (1 + np.exp(2 * z))
        flat = np.abs(z) + np.log1p(np.exp(-2 * np.abs(z))) - np.log(L(2))
        return -(2 * a + n - 1) * flat + waiting(less * up + more * down) - none - prior

    middle = float(mp.atanh(exact))
    points = around(middle, 1 / math.sqrt(n)) + around(0, 1 / math.sqrt(n + float(2 * a))) + list(np.linspace(-40, 40, 80))

    def area(low, high):
        z, w = panels(points, low, high)
        return lse(height(z.astype(L)) + np.log(w.astype(L)))

    whole = lse(np.array([area(-45.0, middle), area(middle, 45.0)]))

    def tails(at):
        at = min(max(math.atanh(at), -44.0), 44.0) if abs(at) < 1 else math.copysign(44.0, at)
        return float(np.exp(area(-45.0, at) - whole)), float(np.exp(area(at, 45.0) - whole))

    return float(whole), tails, float(exact)


def line(xs, ys):
    """The slope as [[distance]] has a mean: how large it is, how many values it is worth, the squares left over, and degrees of freedom."""
    x, y = [mp.mpf(v) for v in xs], [mp.mpf(v) for v in ys]
    n, p, q = len(x), mp.fsum(x) / len(x), mp.fsum(y) / len(y)
    xx, xy = mp.fsum((v - p) ** 2 for v in x), mp.fsum((v - p) * (w - q) for v, w in zip(x, y))
    b = xy / xx
    return b, xx, mp.fsum((w - q - b * (v - p)) ** 2 for v, w in zip(x, y)), n - 2


def slope(xs, ys, width, against=0.0):
    """The same two as [[cauchy]], for a slope less `against`. The width is in standard deviations of x."""
    b, xx, left, df = line(xs, ys)
    return cauchy((b - mp.mpf(against), xx, left, df), mp.nstr(mp.mpf(str(width)) / mp.sqrt(xx / len(xs)), 25))


def flat_slope(xs, ys):
    b, xx, left, df = line(xs, ys)
    se = mp.sqrt(left / df / xx)
    return lambda x: (float(t_tail(-(mp.mpf(x) - b) / se, df)), float(t_tail((mp.mpf(x) - b) / se, df)))


def ln_rates(events, exposures, prior):
    """The log of how probable these counts are if they share a rate, apart from what doesn't depend on it."""
    a, b = map(mp.mpf, prior)
    k, t = mp.mpf(sum(events)), mp.fsum(mp.mpf(x) for x in exposures)
    return a * mp.log(b) - mp.loggamma(a) + mp.loggamma(a + k) - (a + k) * mp.log(b + t)


def rate(events, exposure, prior, against=None):
    """One rate: the log of the Bayes factor, when there is one, and the probabilities below and above a value."""
    a, b = prior[0] + events, float(mp.mpf(prior[1]) + mp.mpf(exposure))
    r = against and mp.mpf(against)
    factor = float(ln_rates([events], [exposure], prior) - (events * mp.log(r) - r * mp.mpf(exposure))) if against and prior[1] else None
    return factor, lambda x: (float(special.gammainc(a, b * max(x, 0))), float(special.gammaincc(a, b * max(x, 0))))


def rates(k, t, l, s, prior):
    """One rate divided by another, over every value of the second one."""
    a, b, p, q = prior[0] + k, prior[0] + l, float(mp.mpf(prior[1]) + mp.mpf(t)), float(mp.mpf(prior[1]) + mp.mpf(s))
    factor = float(ln_rates([k], [t], prior) + ln_rates([l], [s], prior) - ln_rates([k, l], [t, s], prior)) if prior[1] else None

    def tails(x):
        if x <= 0: return 0.0, 1.0
        # The second rate is b / q times exp(z), and the first one has to be x times that.
        turn = math.log(a / p / (x * (b / q)))
        z, w = panels(around(0, 1 / math.sqrt(b)) + around(turn, 1 / math.sqrt(a)) + list(np.linspace(-300, 8, 400)), -700.0 / min(b, 1), 8.0)
        dense = w * np.exp(b * (z - np.expm1(z)))
        at = p * x * (b / q) * np.exp(z)
        return tuple(float((dense * f(a, at)).sum() / dense.sum()) for f in (special.gammainc, special.gammaincc))

    return factor, tails


def known(kind, c):
    """The reference for one of these cases: the log of the Bayes factor, the probabilities, a value to start from, a small step, and where it can be."""
    if kind == "relations":
        factor, tails, r = correlation(c["a"], c["b"], c["prior"][0])
        step = max((1 - r * r), 1e-6) / math.sqrt(len(c["a"]))
        return factor, tails, r, min(step, (1 - abs(r)) / 5), (-1, 1)
    if kind == "slopes":
        b, xx, left, df = line(c["a"], c["b"])
        se = float(mp.sqrt(left / df / xx))
        return *(slope(c["a"], c["b"], c["prior"][0], c["against"]) if c["prior"][0] else (None, flat_slope(c["a"], c["b"]))), float(b), se, (-math.inf, math.inf)
    n = c["events"]
    if len(n) == 1: factor, tails = rate(n[0], c["exposure"][0], c["prior"], c["against"])
    else: factor, tails = rates(n[0], c["exposure"][0], n[1], c["exposure"][1], c["prior"])
    size = [(c["prior"][0] + k) / (c["prior"][1] + t) for k, t in zip(n, c["exposure"])]
    at = size[0] / (size[1] if len(n) == 2 else 1)
    return factor, tails, at, at * min(0.2, math.sqrt(sum(1 / (c["prior"][0] + k) for k in n))), (0, math.inf)


def known_case(kind, **c):
    c = {"a": [], "b": [], "events": [], "exposure": [], "prior": [1.0, 0.0], "level": 0.95, "against": 1.0 if len(c.get("events", [])) == 2 else 0.0, "margin": None, **c}
    factor, tails, at, step, inside = known(kind, c)
    # With a Cauchy prior everything is counted from `against`.
    base = c["against"] if kind == "slopes" and c["prior"][0] else 0.0
    around = summary(tails, c["level"], at - base, step, c["against"] - base, c["margin"], inside)
    return {"kind": kind, **c, "factor": factor, "want": [v + base if i < 3 else v for i, v in enumerate(around)]}
