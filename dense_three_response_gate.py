"""Route actions by components learned from prior teacher reversals, with no task metadata."""

import math
import random
from functools import cache
from pathlib import Path

import dense_three_response_replay as r
from binding_portable import checksum

SCRIPT = Path(__file__)
m, z, p, q, n, a = r.m, r.z, r.p, r.q, r.n, r.a
SEED = 760814
GATE, CONTROL, PERM, REPAIR = (
    "gated",
    "gated-shuffled",
    "wrong-groups",
    "gated-repair",
)
LINKS = {GATE: z.BOOST, CONTROL: z.SHAM, PERM: z.BOOST, REPAIR: z.surgery.FIT}
ORDER = (m.BASE, z.BOOST, z.SHAM, z.surgery.FIT)
act = r.f.c.orig.act


def connect(size, edges):
    labels = list(range(size))
    for i, j in edges:
        if not (0 <= i < size and 0 <= j < size):
            raise ValueError("Invalid action")
        lo, hi = sorted((labels[i], labels[j]))
        labels = [lo if x == hi else x for x in labels]
    return bytes(labels)


@cache
def partition(shuffled=False):
    first, second = [r.f.labels(s) for s in a.DEV]
    y, ids = first
    if ids != second[1]:
        raise ValueError("Different turn topology")
    edges = [
        (y[i], y[j])
        for i, j in zip(ids[::2], ids[1::2], strict=True)
        if y[i] != y[j] and all(y[k] >= 0 and y[k] == second[0][k] for k in (i, j))
    ]
    if len(edges) != 138:
        raise ValueError("Different decision support")
    labels = connect(n.K, edges)
    if shuffled:
        perm = list(labels)
        random.Random(SEED).shuffle(perm)
        labels = bytes(perm)
    return labels


def choose(base, edit, groups):
    if len(groups) != n.K or len(edit) != n.K or not all(map(math.isfinite, edit)):
        raise ValueError("Invalid action data")
    route = p.ACTIONS.index(act(base)[0])
    mask = groups[route]
    allowed = [i for i, g in enumerate(groups) if g == mask]
    maximum = max(edit[i] for i in allowed)
    winners = [i for i in allowed if edit[i] == maximum]
    if len(winners) != 1:
        raise ValueError("Tie in action group")
    return p.ACTIONS[winners[0]], 1, True


def apply(cases, scores):
    """Get all individual predictions before using the environment for scoring."""
    base = scores[m.BASE]
    labels = partition()
    if [choose(v, v, labels) for v in base] != list(map(act, base)):
        raise ValueError("Route rollback failed")
    effects = {}
    for arm in (*scores, *LINKS):
        perm = partition(arm == PERM)
        edit = scores[LINKS.get(arm, arm)]
        choices = []
        outside = changed = 0
        for v, w in zip(base, edit, strict=True):
            pick = choose(v, w, perm) if arm in LINKS else act(w)
            choices.append(pick)
            i, j = (p.ACTIONS.index(x[0]) for x in (act(v), pick))
            if arm in LINKS and perm[i] != perm[j]:
                raise ValueError("Action escaped its component")
            outside += int(labels[i] != labels[j])
            changed += int(i != j)
        effects[arm] = r.u.e.trial.play(cases, choices), changed, outside
    return effects


@cache
def replay(group, s):
    data, _ = r.checked(group, s)
    raw = r.marker(group, s).with_suffix(".bin").read_bytes()
    results = {}
    for d in a.DEPTHS:
        scores = {
            arm: list(n.FLOATS.iter_unpack(r.block(raw, (d, arm)))) for arm in z.ARMS
        }
        for arm, item in apply(r.source(group).panel(s), scores).items():
            if (d, arm) in data and item[0] != data[d, arm]:
                raise ValueError("Replay disagreement")
            results[d, arm] = item
    return results


def bundle(create=False):
    """Write only the nine group bytes. Both deployed score matrices already exist."""
    path = z.ROOT / "groups.bin"
    z.checked()
    if create and not path.exists():
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(partition())
        tmp.replace(path)
    if path.read_bytes() != partition():
        raise ValueError("Wrong group table")
    return checksum(path)
