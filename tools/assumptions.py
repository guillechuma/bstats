"""Shapiro-Wilk, Levene and McNemar with 30 digits, each worked out in another way than bstats does where there is one."""
from fractions import Fraction
from functools import lru_cache
from statistics import NormalDist
import mpmath as m


@lru_cache(None)
def scores(n):
    with m.workdps(30):
        lower = []
        for i in range(1, n // 2 + 1):
            # One step of Newton's method doubles the 16 digits of the start.
            p = (i - m.mpf(3) / 8) / (n + m.mpf(1) / 4)
            at = m.mpf(NormalDist().inv_cdf(float(p)))
            lower.append(at - (m.ncdf(at) - p) / m.npdf(at))
        return lower + [m.mpf(0)] * (n % 2) + [-s for s in reversed(lower)]


def shapiro(xs):
    """W and p by Royston's algorithm AS R94 (1995), step by step as he published it. Three values have an exact p-value."""
    with m.workdps(30):
        x = sorted(Fraction(v) for v in xs)
        n, d = len(x), m.mpf
        poly = lambda cs, u: sum(d(c) * u**i for i, c in enumerate(cs))
        mean = sum(x) / n
        spread = sum((v - mean) ** 2 for v in x)
        score = scores(n)
        whole, u = sum(s * s for s in score), 1 / m.sqrt(n)
        a = [d(0)] * n
        if n == 3:
            a[2] = m.sqrt(d(1) / 2)
        else:
            a[-1] = score[-1] / m.sqrt(whole) + poly("0 .221157 -.147981 -2.07119 4.434685 -2.706056".split(), u)
            k = 1
            if n > 5:
                a[-2] = score[-2] / m.sqrt(whole) + poly("0 .042981 -.293762 -1.752461 5.682633 -3.582633".split(), u)
                k = 2
            rest = (whole - 2 * sum(s * s for s in score[-k:])) / (1 - 2 * sum(v * v for v in a[-k:]))
            for i in range(n // 2, n - k): a[i] = score[i] / m.sqrt(rest)
        for i in range(n // 2): a[i] = -a[n - 1 - i]
        f = lambda v: d(v.numerator) / v.denominator
        w = sum(b * f(v - mean) for b, v in zip(a, x)) ** 2 / f(spread)
        above = lambda z: m.erfc(z / m.sqrt(2)) / 2
        if n == 3:
            p = max(6 / m.pi * (m.asin(m.sqrt(w)) - m.asin(m.sqrt(d(3) / 4))), 0)
            if len(set(x)) < 3: p = d(0)
        elif n <= 11:
            room = poly(["-2.273", ".459"], n) - m.log(1 - w)
            p = d(0) if room <= 0 else above((-m.log(room) - poly(".544 -.39978 .025054 -.0006714".split(), n)) / m.exp(poly("1.3822 -.77857 .062767 -.0020322".split(), n)))
        else:
            p = above((m.log(1 - w) - poly("-1.5861 -.31082 -.083751 .0038915".split(), m.log(n))) / m.exp(poly("-.4803 -.082676 .0030302".split(), m.log(n))))
        return float(w), float(p)


def levene(groups, read=Fraction):
    """F, its p-value and omega squared of the distances from each median, with fractions.

    `read` makes a fraction of a number: as it is stored, or as it is written with `lambda v: Fraction(repr(v))`."""
    far = []
    for g in groups:
        x = sorted(map(read, g))
        middle = (x[(len(x) - 1) // 2] + x[len(x) // 2]) / 2
        far.append([abs(v - middle) for v in x])
    n, k = sum(map(len, far)), len(far)
    whole, means = sum(map(sum, far)) / n, [sum(g) / len(g) for g in far]
    between = sum(len(g) * (u - whole) ** 2 for g, u in zip(far, means))
    within = sum(sum((v - u) ** 2 for v in g) for g, u in zip(far, means))
    if not within: return None
    f, one = between / (k - 1) / (within / (n - k)), within / (n - k)
    with m.workdps(30):
        x, d1, d2 = m.mpf(f.numerator) / f.denominator, m.mpf(k - 1), m.mpf(n - k)
        p = m.betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * x), regularized=True)
    return float(f), float(p), float(max((between - (k - 1) * one) / (between + within + one), 0))


def change(gained, lost, n, tail, level):
    """McNemar's mid-p value as a sum, which counts half of what was seen, and Tango's interval by searching for the likeliest shares."""
    k = gained + lost
    with m.workdps(30):
        def beyond(x, step):
            """The chance of x heads in k throws, and of each number further from the middle."""
            term = m.exp(m.loggamma(k + 1) - m.loggamma(x + 1) - m.loggamma(k - x + 1) - k * m.log(2))
            total = m.mpf(0)
            while 0 <= x <= k and term > total * m.mpf(10) ** -30:
                total += term
                term = term * (k - x) / (x + 1) if step > 0 else term * x / (k - x + 1)
                x += step
            return total
        at_least = lambda x: beyond(x, 1) if 2 * x > k else 1 - beyond(x - 1, -1) if x else m.mpf(1)
        half = m.exp(m.loggamma(k + 1) - m.loggamma(gained + 1) - m.loggamma(lost + 1) - k * m.log(2)) / 2
        above, below = at_least(gained) - half, at_least(lost) - half
        p = {"less": below, "greater": above, "two_sided": min(2 * min(above, below), 1)}[tail]
        def score(t):
            # The share that went from yes to no, when the share that went the other way is `t` more.
            slope = lambda q: (gained / (q + t) if gained else 0) + (lost / q if lost else 0) - 2 * (n - k) / (1 - 2 * q - t)
            low, high = max(m.mpf(0), -t), (1 - t) / 2
            for _ in range(105):
                q = (low + high) / 2
                if n == k or slope(q) > 0: low = q
                else: high = q
            return (m.mpf(gained - lost) / n - t) / m.sqrt((2 * high + t - t * t) / n)
        def end(z):
            low, high = m.mpf(-1), m.mpf(1)
            for _ in range(75):
                t = (low + high) / 2
                if not k and not t: t = m.mpf(10) ** -28
                if score(t) > z: low = t
                else: high = t
            return float((low + high) / 2)
        out = (1 - m.mpf(level)) / (2 if tail == "two_sided" else 1)
        z = m.sqrt(2) * m.erfinv(1 - 2 * out)
        return dict(value=(gained - lost) / n, p=float(p), low=-1.0 if tail == "less" else end(z), high=1.0 if tail == "greater" else end(-z))


def apart(a, n, b, k, d, tail):
    """The score test of whether two proportions differ by exactly d, with the likeliest proportions found by looking and not by a formula."""
    with m.workdps(40):
        d = m.mpf(d)
        slope = lambda p: (a / (p + d) if a else 0) - ((n - a) / (1 - p - d) if n - a else 0) + (b / p if b else 0) - ((k - b) / (1 - p) if k - b else 0)
        low, high = max(m.mpf(0), -d), min(m.mpf(1), 1 - d)
        for _ in range(130):
            p = (low + high) / 2
            if slope(p) > 0: low = p
            else: high = p
        p = (low + high) / 2
        z = (m.mpf(a) / n - m.mpf(b) / k - d) / m.sqrt((p + d) * (1 - p - d) / n + p * (1 - p) / k)
        above, below = m.erfc(z / m.sqrt(2)) / 2, m.erfc(-z / m.sqrt(2)) / 2
        return float(z), float({"greater": above, "less": below, "two_sided": 2 * min(above, below)}[tail])


def koopman(a, n, b, k, tail, level):
    """The ratios of two proportions whose score is as far from 0 as the level says, with the likeliest proportions for each found by looking and not by a formula."""
    with m.workdps(40):
        out = (1 - m.mpf(level)) / (2 if tail == "two_sided" else 1)
        limit = m.sqrt(2) * m.erfinv(1 - 2 * out)
        def score(ratio):
            slope = lambda p: a / p - (n - a) * ratio / (1 - ratio * p) + b / p - (k - b) / (1 - p)
            low, high = m.mpf(0), min(m.mpf(1), 1 / ratio)
            for _ in range(110):
                p = (low + high) / 2
                if slope(p) > 0: low = p
                else: high = p
            p = (low + high) / 2
            return (m.mpf(a) / n - ratio * m.mpf(b) / k) / m.sqrt(ratio * p * (1 - ratio * p) / n + ratio**2 * p * (1 - p) / k)
        def end(z):
            low, high = m.mpf(-20), m.mpf(20)
            for _ in range(80):
                t = (low + high) / 2
                if score(m.exp(t)) > z: low = t
                else: high = t
            return m.exp((low + high) / 2)
        return {"low": end(limit) if a and tail != "less" else m.mpf(0), "high": end(-limit) if tail != "greater" else m.inf}
