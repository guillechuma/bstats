"""The most likely mixture of normal distributions, by far more starts than lib/mixture.blood and with 18 digits."""
import numpy as np

L = np.longdouble


def split(xs, share, mean, sd):
    """For every start (first axis) and group how probable it is for each value, and the log of the likelihood."""
    u = (xs[None, None, :] - mean[:, :, None]) / sd[:, :, None]
    logs = np.log(share)[:, :, None] - np.log(sd)[:, :, None] - u * u / 2
    most = logs.max(1, keepdims=True)
    parts = np.exp(logs - most)
    whole = parts.sum(1, keepdims=True)
    return parts / whole, (most + np.log(whole)).sum((1, 2)) - len(xs) * np.log(2 * np.pi * xs.dtype.type(1)) / 2


def eased(xs, r, same):
    weight = r.sum(2)
    mean = (r * xs).sum(2) / weight
    square = (r * (xs[None, None, :] - mean[:, :, None]) ** 2).sum(2)
    sd = np.sqrt(square / weight) if not same else np.repeat(np.sqrt(square.sum(1, keepdims=True) / len(xs)), r.shape[1], 1)
    return weight / len(xs), mean, sd


# Exactly 5 values are 5 but for rounding.
def sound(n, share, mean, sd): return (share * n >= 5 * (1 - 1e-9)).all(1) & (sd >= 0.001 * sd.max(1, keepdims=True)).all(1) & (sd > 0).all(1)


def slope(xs, v, k, same):
    """How the log of the likelihood changes with the logs of the shares, the means and the logs of the standard deviations."""
    share = np.exp(np.append(v[:k - 1], L(0))); share /= share.sum()
    mean, sd = v[k - 1:2 * k - 1], np.exp(np.repeat(v[2 * k - 1:], k) if same else v[2 * k - 1:])
    r, _ = split(xs, share[None], mean[None], sd[None]); r = r[0]
    u = (xs[None, :] - mean[:, None]) / sd[:, None]
    wide = (r * (u * u - 1)).sum(1)
    return np.concatenate([(r.sum(1) - len(xs) * share)[:k - 1], (r * u).sum(1) / sd, [wide.sum()] if same else wide])


def finished(xs, share, mean, sd, same):
    """Goes to the place without any slope (Newton), or gives None when it isn't a top."""
    k = len(share)
    v = np.concatenate([np.log(share[:-1] / share[-1]), mean, np.log(sd[:1] if same else sd)]).astype(L)
    for _ in range(40):
        g = slope(xs, v, k, same)
        h = np.array([(slope(xs, v + e, k, same) - slope(xs, v - e, k, same)) / (2 * L(1e-6)) for e in np.eye(len(v), dtype=L) * L(1e-6)])
        h = ((h + h.T) / 2).astype(float)
        if not np.isfinite(h).all() or not np.diag(h).all(): return None
        if np.linalg.eigvalsh(h / np.sqrt(np.outer(abs(np.diag(h)), abs(np.diag(h))))).max() > -1e-9: return None
        step = -np.linalg.solve(h, g.astype(float)).astype(L)
        v = v + step * min(1, 0.5 / abs(step).max())
        if abs(step).max() < 1e-17 * max(1, abs(v).max()): break
    else:
        if abs(step).max() > 1e-13: return None
    share = np.exp(np.append(v[:k - 1], L(0)))
    return share / share.sum(), v[k - 1:2 * k - 1], np.exp(np.repeat(v[2 * k - 1:], k) if same else v[2 * k - 1:])


def mixture(xs, k, same, also=None, starts=300, seed=1):
    """`also` is one more place to start from. Gives the log of the likelihood, shares, means and standard deviations, or None."""
    whole = np.array(xs, L); center, scale = whole.mean(), whole.std()
    z = (whole - center) / scale; f = z.astype(float); n, r = len(xs), np.random.default_rng(seed)
    def back(p): return float(split(z, *(v[None] for v in p))[1][0] - n * np.log(scale)), p[0], center + scale * p[1], scale * p[2]
    near = []
    if k == 1: return back((np.array([L(1)]), np.array([L(0)]), np.array([L(1)])))
    if starts: near = searched(f, k, same, r, starts)
    with np.errstate(all="ignore"):
        if also: near.append((np.array(also[0], float), (np.array(also[1]) - float(center)) / float(scale), np.array(also[2]) / float(scale)))
        tops, seen = [], []
        for p in near:
            ln = split(f, *(v[None] for v in p))[1][0]
            if any(abs(ln - s) < 1e-9 for s in seen): continue
            seen.append(ln)
            done = finished(z, *p, same)
            if done and sound(n, *(v[None] for v in done))[0]: tops.append(done)
    if not tops: return None
    best = max(tops, key=lambda p: split(z, *(v[None] for v in p))[1][0]); o = np.argsort(best[1])
    return back(tuple(v[o] for v in best))


def searched(f, k, same, r, starts):
    n = len(f)
    share = r.dirichlet(np.full(k, 2.0), starts); mean = r.choice(f, (starts, k)); sd = np.exp(r.uniform(np.log(0.05), np.log(1.2), (starts, k)))
    if same: sd = np.repeat(sd[:, :1], k, 1)
    with np.errstate(all="ignore"):
        for rounds in (30, 100, 400):
            for _ in range(rounds): share, mean, sd = eased(f, split(f, share, mean, sd)[0], same)
            fine = sound(n, share, mean, sd) & np.isfinite(mean).all(1)
            share, mean, sd = share[fine], mean[fine], sd[fine]
            if not len(share): break
            order = np.argsort(-split(f, share, mean, sd)[1])[:60 if rounds == 30 else 25]
            share, mean, sd = share[order], mean[order], sd[order]
    return [(share[i], mean[i], sd[i]) for i in range(len(share))]
