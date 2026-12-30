"""Coordinate-preserving alignment. No labels are read by this module."""
import bisect
import re
import unicodedata
import numpy as np

MOVES = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (1, 0), (0, 1))
TRANS = str.maketrans("’‘–—\u00ad\u200b", "''--  ")


def normalize(text):
    s = unicodedata.normalize("NFKC", text).translate(TRANS).casefold()
    return re.sub(r"\s+", " ", s).strip()


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def pooled(x, count):
    if count == 1:
        return x
    out = x.copy()
    for delta in range(1, count):
        out[delta:] += x[:-delta]
    return l2(out)


def scores(x, y, ii, jj):
    """Batched dot products on the band only. 4096 pairs per scratch buffer."""
    out = np.empty(ii.size, np.float32)
    for k in range(0, ii.size, 4096):
        r = slice(k, k+4096)
        out[r] = np.einsum('ij,ij->i', x[ii[r]-1], y[jj[r]-1])
    return np.clip(out, -1., 1.)


def walk(x, y, cfg, floor, only_single=False):
    """Monotone band DP in cumulative i+j coordinates, including empty sides."""
    n, m = len(x), len(y)
    if not min(n, m):
        return [(i, i+1, 0, 0, None) for i in range(n)] + [
            (0, 0, j, j+1, None) for j in range(m)]
    band = min(cfg["band"], n, m)
    if band < 1:
        raise ValueError("Band genişliği pozitif olmalı")
    steps = n + m + 1
    width = 2*band + 1
    center = np.arange(steps, dtype=np.int64)*n//(n+m)
    ii = center[:, None] + np.arange(-band, band+1)
    jj = np.arange(steps)[:, None] - ii
    valid = (ii <= n) & (jj <= m)
    transitions = np.full((steps, width, len(MOVES)), -np.inf, np.float32)
    costs = transitions.copy()
    px = {a: pooled(x, a) for a in (1, 2, 3)}
    py = {a: pooled(y, a) for a in (1, 2, 3)}
    for idx, (a, b) in enumerate(MOVES):
        if only_single and (a > 1 or b > 1):
            continue
        select = valid & (ii >= a) & (jj >= b)
        if a*b:
            sims = scores(px[a], py[b], ii[select], jj[select])
            transitions[:, :, idx][select] = sims
            costs[:, :, idx][select] = (sims-floor)*((a+b)/2) - cfg["mergePenalty"]*(a+b-2)
        else:
            costs[:, :, idx][select] = 0.
    # Shifts are constant per antidiagonal. Row padding forbids leaving the band.
    best = np.full((steps+4, width+8), -np.inf, np.float64)
    best[4, 4+band] = 0.
    back = np.zeros((steps, width), np.uint8)
    da, db = np.array(MOVES).T
    offsets = np.arange(width)[:, None] + 4 - da
    for d in range(1, steps):
        last = d-da-db
        shifted = offsets + (center[d]-center[np.maximum(last, 0)])
        candidates = best[last+4, shifted] + costs[d]
        back[d] = candidates.argmax(axis=1)
        best[d+4, 4:width+4] = candidates.max(axis=1)
    if not np.isfinite(best[-1, 4+band]):
        raise ValueError('Yol bulunamadı')
    out, i, j = [], n, m
    while i+j:
        k = i - center[i+j] + band
        idx = back[i+j, k]
        a, b = MOVES[idx]
        value = float(transitions[i+j, k, idx]) if a*b else None
        out.append((i-a, i, j-b, j, value))
        i, j = i-a, j-b
    return out[::-1]


def rival(x, y, i, end, j, stop):
    v = l2(x[i:end].sum(axis=0, keepdims=True))[0]
    around = [k for k in range(max(0, j-3), min(len(y), stop+3)) if k < j or k >= stop]
    return float(np.max(y[around] @ v)) if around else -1.


def align(x, y, cfg, threshold):
    if cfg.get('strategy') != 'chain-first':
        yield from walk(x, y, cfg, threshold)
        return
    # Keep positive one-to-one chain links. Only unresolved gaps enter grouped DP.
    a, b = 0, 0
    for i, u, j, v, score in walk(x, y, cfg, threshold, only_single=True):
        if score is None or score <= threshold:
            continue
        for k, l, p, q, s in walk(x[a:i], y[b:j], cfg, threshold):
            yield a+k, a+l, b+p, b+q, s
        yield i, u, j, v, score
        a, b = u, v
    for k, l, p, q, s in walk(x[a:], y[b:], cfg, threshold):
        yield a+k, a+l, b+p, b+q, s


def bidirectional(x, y, cfg, threshold):
    fwd = align(x, y, cfg, threshold)
    reverse = {(i, u, j, v) for j, v, i, u, _ in align(y, x, cfg, threshold)}
    for i, u, j, v, score in fwd:
        agreed = (i, u, j, v) in reverse
        margin, confidence, reasons = None, 0., []
        if score is None:
            reasons.append("gap")
        else:
            margin = score - max(rival(x, y, i, u, j, v), rival(y, x, j, v, i, u))
            if not agreed:
                reasons.append("reverse")
            if margin < cfg["reviewMargin"]:
                reasons.append("ambiguous")
            if score < cfg["reviewScore"]:
                reasons.append("weak")
            if (u-i, v-j) != (1, 1):
                reasons.append("group")
            confidence = float(np.clip(score - .1*(not agreed) - .1*(margin < 0), 0, 1))
        yield (i, u, j, v), dict(score=score, reverse=agreed, neighborMargin=margin,
                                confidence=confidence, reasons=reasons)


def divisions(left, right, anchors):
    """Use only shared headings, never reference answers or sentence links."""
    def pos(row):
        r = row['ranges'][0]
        return r['page'], r['block'], r['start']
    keys = [[pos(r) for r in side] for side in (left, right)]
    cuts = [(0, 0)]
    for a, b in sorted(anchors):
        i, j = [bisect.bisect_left(k, x) for k, x in zip(keys, (a, b))]
        if cuts[-1][0] < i < len(left) and cuts[-1][1] < j < len(right):
            cuts.append((i, j))
    cuts.append((len(left), len(right)))
    return cuts

