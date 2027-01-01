"""Recheck autonomous searches at two thresholds with the alternative-year MCP catalog."""

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_scale_response_trial as trial
import dense_threshold as threshold
from binding_portable import checksum
from width_study import read

s = threshold.s
search = threshold.trial.search
d, c, j = trial.d, trial.c, trial.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "year"
SEAL = ROOT / "verified.json"
OLD, NEW = "original", "reversed"
TESTS = OLD, NEW
ORDER = (*d.ctx.ARMS, *d.EDITED, c.RESET)
T = threshold.SHORT


def reference():
    return {OLD: s.checked(T)[0]["teacher"], NEW: threshold.checked(T)}


def seal():
    book = s.b.load()
    if (
        set(book.TOPICS) & set(d.f.steps.d.NAMES)
        or len(set(book.TOPICS)) != 12
        or s.config(T)["limit"] != 24
        or threshold.seal() != read(threshold.READY)
    ):
        raise ValueError("Unverified subjects, threshold or budget")
    for label in s.LABELS:
        a = s.panel(book, label)
        b = threshold.panel(book, label)
        for x, y in zip(a, b, strict=True):
            if (
                x["uid"] != y["uid"]
                or s.e.target(x, book.catalog) == s.e.target(y, book.catalog)
                or s.e.keys(x) != s.e.keys(y)
            ):
                raise ValueError("Threshold does not isolate a decision")
    reference()
    return {
        "source": s.seal(),
        "counterfactual": read(threshold.READY),
        "teachers": [checksum(m.marker(T)) for m in (s, threshold)],
        "drivers": [
            checksum(SCRIPT),
            *(checksum(Path(m.__file__)) for m in (s, threshold, search)),
        ],
    }


def prepare():
    now = seal()
    if SEAL.is_file():
        return j.c.load(SEAL, now)
    ROOT.mkdir(parents=True, exist_ok=True)
    for label in s.LABELS:
        asyncio.run(s.evaluate(None, "direct", label=label))
        asyncio.run(threshold.evaluate(None, "direct", label))
    j.c.save(SEAL, now, {"calls": True}, lambda f: j.c.load(f, seal()))
    print("Verified two budgets, wordings, teacher panels and MCP evidence", flush=True)


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown file")
    return ROOT / (m + ".json")


def deployment(m):
    return d.deployment(d.ZERO if m == c.RESET else m)


def config(m):
    marker(m)
    baseline = search.config("intact-restored", "year")
    if (
        baseline["batch"] != 12
        or baseline["budget"] != 24
        or baseline["mode"] != "direct"
    ):
        raise ValueError("Different tool conditions")
    _, ref, _ = deployment(m)
    parent = d.ctx.READY if m in d.ctx.ARMS or m == c.RESET else d.READY
    return {
        **ref,
        "runtime": search.c.m.runtime.checked(),
        "batch": 12,
        "budget": 24,
        "seal": read(SEAL)["digest"],
        "driver": checksum(SCRIPT),
        "role": m,
        "files": read(parent)["digest"],
        "reference": checksum(trial.previous.stage(trial.TOOLS).marker(c.RESET)),
    }


def scored(data):
    if set(data) != set(TESTS):
        raise ValueError("Partial year comparison")
    book = s.b.load()
    scores = {}
    for mode, items in data.items():
        if (
            set(items) != set(s.LABELS) | {"buffers"}
            or set(items["buffers"]) != {"model", "adapter", "KV", "compute"}
            or not all(
                0 < z < math.inf
                for z in (
                    *items["buffers"].values(),
                    *(items[l]["seconds"] for l in s.LABELS),
                )
            )
        ):
            raise ValueError("Invalid costs")
        scores[mode] = {}
        for label in s.LABELS:
            cases = (s if mode == OLD else threshold).panel(book, label)
            scores[mode][label] = s.g.score(
                items[label]["rows"],
                "direct",
                cases=cases,
                directory=book,
                catalog=book.catalog,
            )
    return scores


def checked(m, file=None):
    data = j.c.load(file or marker(m), config(m))
    outcome = scored(data)
    if m == c.RESET:
        scores, old = checked(d.ZERO)
        if scores != outcome or any(
            data[k][label]["rows"] != old[k][label]["rows"]
            for k in TESTS
            for label in s.LABELS
        ):
            raise ValueError("Repeat trajectory changed")
    return outcome, data


async def changed(engine, mode, *, label):
    return await threshold.evaluate(engine, mode, label)


def run(m):
    prepare()
    if marker(m).exists():
        return checked(m)
    cfg = config(m)
    _, ref, paths = deployment(m)
    d.tr.r.t.a.verify(ref, paths)
    model, adapter = paths
    alternate = j.d.previous.isolate(search)
    alternate.season = SimpleNamespace(evaluate=changed)
    data = {}
    for mode, branch in ((OLD, search), (NEW, alternate)):
        data[mode] = branch.collect(
            "recheck-" + m,
            "year",
            model,
            cfg,
            adapter,
            ROOT / (m + "-" + mode + ".log"),
        )
    d.tr.r.t.a.verify(ref, paths)
    j.c.save(marker(m), cfg, data, lambda f: checked(m, f))
    print("Both thresholds verified", m, flush=True)


def jobs():
    from campaign import Work

    cmd = (*j.c.d.job().command[:-2], SCRIPT.name)
    deps = [
        s.marker(T),
        threshold.marker(T),
        trial.previous.stage(trial.TOOLS).marker(c.RESET),
    ]
    yield Work("oriented-year-seal", SEAL, (*cmd, "seal"), tuple(deps))
    deps.append(SEAL)
    for m in ORDER:
        if m == d.EDITED[0]:
            deps.append(trial.stage(trial.TOOLS).marker(c.RESET))
        yield Work("oriented-year-" + m, marker(m), (*cmd, m), tuple(deps))
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "seal":
            prepare()
        else:
            run(sys.argv[1])
