from __future__ import annotations

BOOT, FLIPS, BSEED, HSEED = 10_000, 19_999, 2026112522, 2026112521


def draw_random(top, L, G, rng, k):
    top_set = {tuple(x) for x in top}
    layers = sorted({l for l, _ in top})
    chosen, short = [], 0
    for l in layers:
        c = sum(1 for x in top if x[0] == l)
        cand = [g for g in range(G) if (l, g) not in top_set]
        take = min(c, len(cand))
        chosen += [(l, int(g)) for g in rng.choice(cand, size=take, replace=False)]
        short += c - take
    if short:
        pool = [
            (l, g) for l in layers for g in range(G) if (l, g) not in top_set and (l, g) not in chosen
        ]
        chosen += [tuple(pool[i]) for i in rng.choice(len(pool), size=short, replace=False)]
    assert len(set(chosen)) == k
    return sorted([list(x) for x in chosen]), short
