"""Compare sorted weights, paired activation exchanges and original scores on disjoint requests."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_transfer as u
import dense_three_response_panel as panel
import dense_three_response_sort as z
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
a, n, m, f = z.a, z.n, z.m, z.f
q, p = a.q, a.p
OLD, NEW = COHORTS = ("diagnosis", "independent")
KEYS = tuple((d, arm) for d in a.DEPTHS for arm in (*z.ARMS, u.RESTORE))
SIZE = 384 * n.FLOATS.size


def source(group):
    if group not in COHORTS:
        raise ValueError("Unknown cohort")
    return a if group == OLD else panel.capture()


def head(d, arm):
    return z.head(d, m.BASE if arm == u.RESTORE else arm)


def marker(group, s):
    source(group)
    if s not in a.TEST:
        raise ValueError("Use evaluation cases only")
    return z.ROOT / group / (s + ".json")


def config(group, s):
    marker(group, s)
    src = source(group)
    src.checked(s)
    z.checked()
    if group == OLD:
        u.checked(s)
    return {
        "script": checksum(SCRIPT),
        "prior": checksum(u.SCRIPT),
        "group": group,
        "form": s,
        "models": read(z.DONE)["digest"],
        "capture": read(src.marker(s))["digest"],
        "comparison": read(u.marker(s))["digest"] if group == OLD else None,
    }


def exchange(x, frame):
    import numpy as np

    if x.ndim != 2 or len(x) % 2:
        raise ValueError("Invalid pair batch")
    return x + z.component(x[np.arange(len(x)) ^ 1] - x, frame)


def swaps(src, s, x, w, frames):
    import numpy as np

    keys = {key: i for i, key in enumerate(src.requests(s))}
    rows = src.panel(s)
    idx = [keys[q.follow(v) if v.move else (v.system, v.user)] for v in rows]
    vals = x[idx]
    labels = np.asarray([p.ACTIONS.index(v.target) for v in rows])
    j = np.arange(len(labels))
    if np.any(labels == labels[j ^ 1]):
        raise ValueError("Identical alternative actions")
    original = m.predict(vals, w)
    correct = (original.argmax(1) == labels).reshape(-1, 2).all(1)
    out = []
    for name in z.FRAMES:
        changed = exchange(vals, frames[name])
        if not np.allclose(exchange(changed, frames[name]), vals, atol=1e-9, rtol=0):
            raise ValueError("Failed activation restoration")
        after = m.predict(changed, w)
        switched = (after.argmax(1) == labels[j ^ 1]).reshape(-1, 2).all(1)
        delta = after - original
        moved = (delta[j, labels[j ^ 1]] > delta[j, labels]).reshape(-1, 2).all(1)
        for skill in q.SKILLS:
            select = np.asarray([v.skill == skill for v in rows[::2]])
            out.append(
                [
                    name,
                    skill,
                    int((correct & select).sum()),
                    int((correct & select & switched).sum()),
                    int((moved & select).sum()),
                ]
            )
    return out


def compute(group, s):
    import numpy as np

    src = source(group)
    scores = []
    effects = []
    for d in a.DEPTHS:
        x = src.states(s, d)
        train = f.training(d)[0]
        frames = z.frames(train)
        original = f.weights(d, m.BASE)
        effects.extend([[d, *v] for v in swaps(src, s, x, original, frames)])
        for arm in (*z.ARMS, u.RESTORE):
            w = (
                np.frombuffer(head(d, arm).read_bytes(), offset=4, dtype="<f4")
                .reshape(n.K, n.D + 1)
                .astype(float)
            )
            y = m.predict(x, w)
            if arm in z.EDITS:
                _, name, factor, *_ = z.checked()[head(d, arm).name]
                transformed = x + factor * z.component(x - train.mean(0), frames[name])
                if not np.allclose(
                    y, m.predict(transformed, original), rtol=0, atol=2.0e-6
                ):
                    raise ValueError(
                        "Independent activation change disagrees with saved weights"
                    )
            if not np.isfinite(y).all():
                raise ValueError("Invalid scores")
            scores.append(y.astype("<f8").tobytes())
    return b"".join(scores), effects


def block(raw, key, keys=KEYS):
    start = keys.index(key) * SIZE
    data = raw[start : start + SIZE]
    if len(data) != SIZE:
        raise ValueError("Partial replay block")
    return data


@cache
def checked(group, s, file=None):
    dest = marker(group, s)
    sha, effects = n.STORE.load(file or dest, config(group, s))
    path = dest.with_suffix(".bin")
    if checksum(path) != sha or path.stat().st_size != len(KEYS) * SIZE:
        raise ValueError("Changed replay")
    if [v[:3] for v in effects] != [
        [d, name, k] for d in a.DEPTHS for name in z.FRAMES for k in q.SKILLS
    ]:
        raise ValueError("Missing exchanges")
    for _, _, _, both, reversed_, moved in effects:
        if not 0 <= reversed_ <= both <= q.N or not reversed_ <= moved <= q.N:
            raise ValueError("Invalid exchange counts")
    src = source(group)
    raw = path.read_bytes()
    old = u.marker(s).with_suffix(".bin").read_bytes() if group == OLD else None
    result = {}
    verify = isolated(u)
    verify.head = head
    with src.checked(s)[0].open("rb") as traces:
        for d, arm in KEYS:
            chunk = block(raw, (d, arm))
            if arm == u.RESTORE:
                if chunk != block(raw, (d, m.BASE)):
                    raise ValueError("Failed score restoration")
                continue
            if (
                old
                and arm in (m.BASE, z.surgery.FIT)
                and block(old, (d, arm), u.KEYS) != chunk
            ):
                raise ValueError("Different pooled or repair score")
            verify.scalar_verify(s, d, arm, chunk, traces)
            actions = [f.c.orig.act(v) for v in n.FLOATS.iter_unpack(chunk)]
            result[d, arm] = u.e.trial.play(src.panel(s), actions)
    return result, effects


def run(group, s):
    dest = marker(group, s)
    if dest.is_file():
        return checked(group, s)
    cfg = config(group, s)
    data, effects = compute(group, s)
    if (data, effects) != compute(group, s):
        raise ValueError("Nonreproducible sorted response")
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest.with_suffix(".bin")
    path.write_bytes(data)
    n.STORE.save(
        dest, cfg, [checksum(path), effects], lambda tmp: checked(group, s, tmp)
    )
    print("Verified sorted response", group, s, flush=True)


def jobs():
    yield z.job()
    base = z.job()
    yield from panel.jobs()
    for group in COHORTS:
        for s in a.TEST:
            yield replace(
                base,
                key="portable-exit-sort-" + group + "-" + s,
                marker=marker(group, s),
                command=(*base.command[:-1], SCRIPT.name, group, s),
                requires=(
                    z.DONE,
                    u.marker(s) if group == OLD else source(group).marker(s),
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
