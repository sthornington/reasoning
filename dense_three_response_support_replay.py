"""Score the availability edits on independent requests and audit the same-label margins."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_response_support as fit
import dense_three_response_support_panel as panel
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
r, g, n, a = fit.r, fit.g, fit.n, fit.a
D = fit.D
FRESH = "reserved"
ALL = (*r.COHORTS, FRESH)
RESET = "rollback"
KEYS = tuple(
    (base, method) for base in fit.BASES for method in (fit.PLAIN, *fit.EDITS, RESET)
)


def source(cohort):
    return panel.stage().capture() if cohort == FRESH else r.source(cohort)


def marker(cohort, s):
    if cohort not in ALL or s not in a.TEST:
        raise ValueError("Not a comparison split")
    return fit.ROOT / "scores" / cohort / (s + ".json")


def head(d, key):
    if d != D:
        raise ValueError("Wrong physical exit")
    base, kind = key
    return fit.head(base, fit.PLAIN if kind == RESET else kind)


def config(cohort, s):
    marker(cohort, s)
    fit.checked()
    src = source(cohort)
    src.checked(s)
    if cohort != FRESH:
        r.checked(cohort, s)
    return {
        "script": checksum(SCRIPT),
        "source": read(src.marker(s))["digest"],
        "files": read(fit.DONE)["digest"],
        "prior": checksum(r.SCRIPT),
        "cohort": cohort,
        "form": s,
    }


def evaluate(cases, values):
    results = {}
    queries = a.p.all_requests(cases)
    allowed = [fit.permitted(k) for k in queries]
    for base in fit.BASES:
        original = values[base, fit.PLAIN]
        for method in fit.METHODS:
            scores = original if method == fit.MASK else values[base, method]
            actions = []
            drift = 0.0
            invalid = changed = 0
            i, j = map(g.p.ACTIONS.index, ("YES", "NO"))
            for before, after, valid in zip(original, scores, allowed, strict=True):
                chosen = (
                    fit.restrict(after, valid) if method == fit.MASK else g.act(after)
                )
                actions.append(chosen)
                invalid += int(g.p.ACTIONS.index(chosen[0]) not in valid)
                drift = max(drift, abs((after[i] - after[j]) - (before[i] - before[j])))
                changed += int((after[i] > after[j]) != (before[i] > before[j]))
            if drift > 4.0e-6 or (method == fit.MASK and invalid):
                raise ValueError("Invalid interface or margin")
            result = r.u.e.trial.play(cases, actions)
            results[base, method] = result, invalid, changed, drift
    return results


@cache
def checked(cohort, s, file=None):
    dest = marker(cohort, s)
    sha = n.STORE.load(file or dest, config(cohort, s))
    data = dest.with_suffix(".bin")
    if checksum(data) != sha or data.stat().st_size != len(KEYS) * r.SIZE:
        raise ValueError("Altered support replay")
    src = source(cohort)
    raw = data.read_bytes()
    prior = (
        r.marker(cohort, s).with_suffix(".bin").read_bytes()
        if cohort != FRESH
        else None
    )
    verify = isolated(r.u)
    verify.head = head
    values = {}
    with src.checked(s)[0].open("rb") as traces:
        for key in KEYS:
            base, method = key
            chunk = r.block(raw, key, KEYS)
            if method == RESET:
                if chunk != r.block(raw, (base, fit.PLAIN), KEYS):
                    raise ValueError("Failed baseline restoration")
                continue
            if method == fit.PLAIN and prior and chunk != r.block(prior, (D, base)):
                raise ValueError("Different original weights or scores")
            verify.scalar_verify(s, D, key, chunk, traces)
            values[key] = list(n.FLOATS.iter_unpack(chunk))
    return evaluate(src.panel(s), values)


def compute(cohort, s):
    import numpy as np

    x = source(cohort).states(s, D)
    out = []
    for key in KEYS:
        w = (
            np.frombuffer(head(D, key).read_bytes(), offset=4, dtype="<f4")
            .reshape(n.K, n.D + 1)
            .astype(float)
        )
        y = fit.m.predict(x, w)
        if not np.isfinite(y).all():
            raise ValueError("Invalid score")
        out.append(y.astype("<f8").tobytes())
    return b"".join(out)


def run(cohort, s):
    dest = marker(cohort, s)
    if dest.is_file():
        return checked(cohort, s)
    cfg = config(cohort, s)
    raw = compute(cohort, s)
    if raw != compute(cohort, s):
        raise ValueError("Different support scores on repeat")
    dest.parent.mkdir(exist_ok=True, parents=True)
    data = dest.with_suffix(".bin")
    data.write_bytes(raw)
    n.STORE.save(dest, cfg, checksum(data), lambda tmp: checked(cohort, s, tmp))
    print("Verified availability", cohort, s, flush=True)


def jobs():
    yield fit.job()
    yield from panel.jobs()
    form = fit.job()
    for cohort in ALL:
        for s in a.TEST:
            dep = source(cohort).marker(s) if cohort == FRESH else r.marker(cohort, s)
            yield replace(
                form,
                key=f"portable-exit-available-{cohort}-{s}",
                marker=marker(cohort, s),
                command=(*form.command[:-1], SCRIPT.name, cohort, s),
                requires=(fit.DONE, dep),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
