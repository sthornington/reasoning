"""Run every transferred tool policy through the complete reloaded model."""

import sys
from functools import cache
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import dense_month_transfer as edit
from binding_portable import checksum
from followups import row
from width_study import read

ev, cap = edit.ev, edit.cap
cases = ev.cases
BASE, RESET = "joint", "restore"
ORDER = (BASE, *edit.ARMS, RESET)
REPEAT = [32 * i + i % 8 for i in range(cases.HALF // 32)]
START = "**Did the intervened teacher improve the narrower model’s own tool choices?**"


@cache
def study(k, arm):
    if k not in edit.FILES or arm not in ORDER:
        raise ValueError("Unknown policy")
    module = cap.parent.isolated(ev)
    module.cases = SimpleNamespace(
        ROOT=edit.ROOT / "check" / arm,
        READY=cases.READY,
        N=cases.HALF,
        checked=lambda: cases.checked()[cases.HALF :],
    )
    module.REPLAY = REPEAT
    stage = module.capture(k).stage(k)
    original = stage.prior.pack.verify
    previous = stage.config

    def verify(name):
        if name != k:
            raise ValueError("Changed layout")
        info, files = original(k)
        if arm in (BASE, RESET):
            return info, files
        weights = edit.checked(k)[arm]
        if any(info[q] != weights[q] for q in ("model", "parameters", "bytes")):
            raise ValueError("Changed base or size")
        return {**info, **weights}, (files[0], edit.adapter(k, arm))

    stage.prior.pack.verify = verify

    def configuration(name):
        cfg, files = previous(name)
        return {
            **cfg,
            "comparison": checksum(Path(__file__)),
            "edit": read(edit.marker(k))["digest"],
            "arm": arm,
        }, files

    stage.config = configuration
    return module


def stage(k, arm):
    return study(k, arm).capture(k).stage(k)


def marker(k, arm):
    return stage(k, arm).marker(k)


def checked(k, arm):
    inputs = cases.checked()[cases.HALF :]
    data = study(k, arm).checked(k)["records"][: cases.HALF]
    if [v[2] for v in data] != [len(s) for s, _ in inputs]:
        raise ValueError("Wrong prompts")
    if arm in (BASE, RESET):
        old = ev.checked(k)["records"][cases.HALF : cases.N]
        if any(x[1:] != y[1:] for x, y in zip(data, old, strict=True)):
            raise ValueError("Wrong original actions")
    return data


def evaluate(data, labels, substitute):
    if len(labels) != cases.HALF or len(data) != len(labels):
        raise ValueError("Missing responses")
    correct = {
        i
        for i, (x, y) in enumerate(zip(data, labels, strict=True))
        if bool(i & 16) == substitute and x[4] == y
    }
    starts = [i for i in range(0, len(labels), 8) if bool(i & 16) == substitute]

    def good(i, n):
        return all(i + j in correct for j in range(n))

    def score(r):
        return 0.5 * (r[8] + r[9]) - r[13]

    return {
        "hits": correct,
        "four": sum(good(i, 4) for i in starts),
        "eight": sum(good(i, 8) for i in starts),
        "web": sum(i + 2 in correct for i in starts),
        "card": sum(i in correct and i + 1 in correct for i in starts),
        "verdict": sum(i + 3 in correct for i in starts),
        "delta": fmean(
            (score(data[i + 3]) - score(data[i + 2]))
            - (score(data[i + 1]) - score(data[i]))
            for i in starts
        ),
    }


def passes(scores):
    current = scores[edit.CLAMP]
    return (
        not scores[BASE][False]["hits"] - current[False]["hits"]
        and current[True]["delta"] > scores[edit.ORDINARY][True]["delta"]
        and all(
            current[True]["four"] > scores[a][True]["four"]
            and len(current[True]["hits"]) > len(scores[a][True]["hits"])
            for a in (BASE, edit.ORDINARY, edit.SWAP, edit.CONTROL)
        )
    )


def report():
    lines, checks = [], []
    for k in edit.FILES:
        if not marker(k, BASE).is_file():
            continue
        labels = [y for _, y in cases.checked()[cases.HALF :]]
        scores = {}
        for arm in ORDER:
            if not marker(k, arm).exists():
                break
            data = checked(k, arm)
            scores[arm] = {}
            for mode in (False, True):
                summary = scores[arm][mode] = evaluate(data, labels, mode)
                prior = scores[BASE][mode]["hits"]
                hit = summary["hits"]
                lines.append(
                    row(
                        k,
                        arm,
                        "substituted" if mode else "omitted",
                        len(hit),
                        len(hit - prior),
                        len(prior - hit),
                        *(
                            summary[q]
                            for q in ("card", "web", "verdict", "four", "eight")
                        ),
                        f"{summary['delta']:.3f}",
                    )
                )
        if RESET in scores:
            checks.append(k + (" passed." if passes(scores) else " failed."))
    if not lines:
        return []
    return [
        START
        + " [Transfer two relative scores through two previously empty adapter directions](ACTIVATIONS.md#can-an-intervention-in-wide-teach-two-smaller-files-how-to-choose-a-tool). Use the reloaded model and all vocabulary tokens. Right counts exact first tokens including the correct verdict on 192 histories. Gained and Lost compare with Joint. Card requires both missing-card requests. Web, Verdict, Four and Eight require the indicated choices out of 24. The last column measures the signed interaction. The omitted histories also differ in length.",
        "",
        "| File | Transfer | Records | Right | Gained | Lost | Card | Web | Verdict | Four | Eight | Interaction |",
        "|---|---|---|" + "---:|" * 9,
        *lines,
        "",
        (
            "Each deployment retains 2,632,359,936 parameters and 1,259,986,304 bytes. "
            + " ".join(checks)
        ).rstrip(),
        "",
    ]


def jobs():
    from campaign import Work

    yield from edit.jobs()
    for arm in ORDER:
        for k in edit.FILES:
            needs = [edit.marker(k)]
            if arm != BASE:
                needs.append(marker(k, BASE))
            if arm == RESET:
                needs.extend(marker(k, a) for a in edit.ARMS)
            yield Work(
                f"month-policy-{k}-{arm}",
                marker(k, arm),
                (*cap.d.CMD[:-1], "dense_date_policy.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        key, name = sys.argv[1:]
        stage(key, name).capture(key)
        checked(key, name)
        print("Verified independent policy", key, name, flush=True)
