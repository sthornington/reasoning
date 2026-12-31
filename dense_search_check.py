"""Hold out twelve exhibits for full-vocabulary action tests with real files."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_search_fit as fit
from binding_portable import checksum
from followups import row
from width_study import read

source = fit.capture
cases = source.cases
BASE = "paired"
ARMS = (BASE, fit.STRUCT, fit.DIRECT, fit.OFF)
REPEAT = [32 * i + i % 8 for i in range(cases.HALF // 32)]
START = "**Which tool choices survive single-token changes after editing?**"


@cache
def experiment(k, arm):
    if k not in fit.FILES or arm not in ARMS:
        raise ValueError("Unknown policy check")
    module = fit.cap.parent.isolated(source)
    module.cases = SimpleNamespace(
        ROOT=cases.ROOT / "audit" / arm,
        READY=cases.READY,
        N=cases.HALF,
        checked=lambda: cases.checked()[cases.HALF :],
    )
    module.REPLAY = REPEAT
    stage = module.capture(k).stage(k)
    owner, rule = (fit.origin, fit.origin.PRODUCT) if arm == BASE else (fit, arm)
    original = stage.prior.pack.verify
    previous = stage.config

    def verify(name):
        if name != k:
            raise ValueError("Changed model")
        before, _ = original(k)
        edit = owner.checked(k)["edits"][rule]
        if any(before[q] != edit[q] for q in ("bytes", "parameters")):
            raise ValueError("Changed size")
        return {**before, **edit}, (owner.model(k), owner.path(k, rule))

    stage.prior.pack.verify = verify

    def configuration(name):
        cfg, files = previous(name)
        return {
            **cfg,
            "policy": checksum(Path(__file__)),
            "arm": arm,
            "fit": read(owner.marker(k))["digest"],
        }, files

    stage.config = configuration
    return module


def runner(k, arm):
    return experiment(k, arm).capture(k).stage(k)


def decisions(data):
    rows = [r[4] for r in data]
    if len(rows) != cases.HALF:
        raise ValueError("Wrong evaluation size")
    return rows


def matched(rows, labels, substitute):
    if len(rows) != len(labels) or len(labels) != cases.HALF:
        raise ValueError("Changed held-out data")

    def right(x, y):
        if y in (source.YES, source.NO):
            return x in (source.YES, source.NO)
        if y not in (source.FACT, source.WEB):
            raise ValueError("Bad state")
        return x == y

    return {
        i
        for i, (x, y) in enumerate(zip(rows, labels, strict=True))
        if bool(i & 16) == substitute and right(x, y)
    }


def report():
    lines = []
    for k in fit.FILES:
        if not runner(k, BASE).marker(k).is_file():
            continue
        inputs = cases.checked()
        labels = [a for _, a in inputs[cases.HALF :]]
        joint = decisions(source.checked(k)["records"][cases.HALF : cases.N])
        old = {mode: matched(joint, labels, mode) for mode in (False, True)}
        intermediate = {}
        for arm in ARMS:
            if not runner(k, arm).marker(k).is_file():
                continue
            raw = experiment(k, arm).checked(k)
            rows = decisions(raw["records"][: cases.HALF])
            if [r[2] for r in raw["records"][: cases.HALF]] != [
                len(p) for p, _ in inputs[cases.HALF :]
            ]:
                raise ValueError("Different prompts")
            for mode in (False, True):
                now = matched(rows, labels, mode)
                stats = source.metrics(rows, labels, mode)
                if sum(stats[:3]) != len(now):
                    raise ValueError("Wrong action count")
                if arm == BASE:
                    intermediate[mode] = now
                prev = intermediate[mode]
                lines.append(
                    row(
                        k,
                        arm,
                        "substitute" if mode else "omit",
                        len(now),
                        len(now - old[mode]),
                        len(old[mode] - now),
                        len(now - prev),
                        len(prev - now),
                        *stats,
                    )
                )
    if not lines:
        return []
    return [
        START
        + " [Reload each policy on the twelve held-out exhibits](ACTIVATIONS.md#does-the-policy-recognize-what-is-missing-on-unseen-exhibits). Paired uses the 120B comparison alone. Gained and lost count correct action types against Joint and Paired separately. The first token wins over the whole vocabulary. The columns from FACT through Eight use the same definitions as the unedited files above. Each history is supplied independently.",
        "",
        "| File | Rule | Context | Right /192 | Gained vs Joint | Lost vs Joint | Gained vs Paired | Lost vs Paired | FACT /48 | WEB /48 | Answer /96 | Verdict /96 | Name /48 | Date /48 | Ignore /24 | Four /24 | Next /24 | Stop /24 | Eight /24 |",
        "|---|---|---|" + "---:|" * 16,
        *lines,
        "",
    ]


def jobs():
    from campaign import Work

    for arm in ARMS:
        for k in fit.FILES:
            needs = [fit.origin.marker(k), source.capture(k).stage(k).marker(k)]
            if arm != BASE:
                needs.extend((fit.marker(k), runner(k, BASE).marker(k)))
            yield Work(
                f"search-check-{arm}-{k}",
                runner(k, arm).marker(k),
                (*fit.cap.d.CMD[:-1], "dense_search_check.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k, arm = sys.argv[1:]
        runner(k, arm).capture(k)
        experiment(k, arm).checked(k)
        print("Verified held-out choices", k, arm, flush=True)
