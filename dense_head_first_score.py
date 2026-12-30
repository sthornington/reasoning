"""Evaluate first-token mediation separately from ordinary deployed predictions."""

import math
from pathlib import Path

import dense_head_first as f
from binding_portable import checksum
from width_study import read

t, w, s = f.t, f.w, f.s
SCORE = f.ROOT / "scores.json"
SPLIT = "split"
STAGES = t.earlier.STAGES
DRAWS = t.d.PARTS
ORDINARY = "ordinary"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "native": read(f.DONE)["digest"],
        "edits": read(w.DONE)["digest"],
        "histories": t.score_config(),
        "transfer": f.config(),
    }


def discrepancy(raw, ref):
    import numpy as np

    f.verify_prefix(raw, ref)
    energy = error = 0.0
    for kind, j, lo, _, hi in s.split(raw, f.ONE):
        if kind != s.VALUES or j == 0:
            continue
        observed, target = (
            np.frombuffer(x[lo:hi], dtype="<f2").astype("d") for x in (raw, ref)
        )
        energy += float(np.sum(target**2))
        error += float(np.sum((target - observed) ** 2))
    if not energy > 0 or not 0 <= error < math.inf:
        raise ValueError("Invalid activation energy")
    return error / energy


def means(rows):
    return [sum(rows[stage][i] for stage in STAGES) / 4 for i in (0, 1)]


def metrics(x, y):
    return dict(zip(STAGES, t.earlier.summarize(x, y), strict=True))


def change(entry):
    intact, donor = (means(entry[m]) for m in (s.SELF, s.DONOR))
    return [b - a for a, b in zip(intact, donor, strict=True)]


def predictions(data, k):
    if k not in w.SOURCE:
        raise ValueError("Unknown model")
    repair = data[k + "-" + w.SUM]
    baseline = data[k]
    flips = change(baseline)
    residual = change(repair)
    result = {
        "donor": all(x < 0 for x in flips),
        "attenuated": all(
            abs(b) < abs(a) for a, b in zip(flips, residual, strict=True)
        ),
        "first_value": repair["error"] < baseline["error"],
    }
    for name in (t.VIEWS[0], *DRAWS):

        def group(row, name=name):
            return (
                means(row[ORDINARY]) if name == t.VIEWS[0] else row[ORDINARY][name][:2]
            )

        intended = group(repair)
        result[name] = all(
            all(a < b for a, b in zip(intended, group(ref), strict=True))
            for ref in (baseline, data[k + "-" + w.CONTRAST])
        )
    return result


def checked(file=SCORE):
    data = s.c.load(file, config())
    if set(data) != set(w.ALL):
        raise ValueError("Missing arms")
    for arm, report in data.items():
        expected = set()
        if arm in w.SCANS:
            expected.update(("error", SPLIT))
            if not 0 <= report["error"] < math.inf or (report["error"] == 0) != (
                arm == s.WIDE
            ):
                raise ValueError("Invalid first-token observation")
            if arm != s.WIDE:
                expected.update((s.SELF, s.DONOR))
        if arm != s.WIDE:
            expected.add(ORDINARY)
        if set(report) != expected:
            raise ValueError("Missing condition")
        for m, conditions in report.items():
            if m == "error":
                continue
            limit = dict.fromkeys(STAGES, 64)
            if m == ORDINARY:
                limit.update(zip(DRAWS, t.d.SIZES, strict=True))
            if conditions.keys() != limit.keys():
                raise ValueError("Missing stages")
            for step, (dist, err, flips) in conditions.items():
                if not (
                    0 <= dist <= 1
                    and 0 <= err < math.inf
                    and type(flips) is int
                    and 0 <= flips <= limit[step]
                ):
                    raise ValueError("Invalid assessment")
    return data


def run():
    import numpy as np

    if SCORE.exists():
        return checked()
    cfg = config()
    t.checked(deep=True)
    w.checked()
    f.checked(deep=True)
    original = t.summaries()

    def arr(arm, mode):
        return np.memmap(
            f.path(arm, mode), dtype="<f4", mode="r", shape=t.earlier.COUNTS
        )

    first, other = t.VIEWS
    ref = f.bank(s.WIDE).read_bytes()
    base = arr(s.WIDE, first)
    held = arr(s.WIDE, other)
    split = arr(s.WIDE, s.SELF)
    data = {}
    for arm in w.ALL:
        report = {}
        if arm in w.SCANS:
            report["error"] = discrepancy(f.bank(arm).read_bytes(), ref)
            report[SPLIT] = metrics(arr(arm, first), arr(arm, s.SELF))
            if arm != s.WIDE:
                for m in (s.SELF, s.DONOR):
                    report[m] = metrics(split, arr(arm, m))
        if arm != s.WIDE:
            report[ORDINARY] = {
                **metrics(base, arr(arm, first)),
                **t.d.responses(held, arr(arm, other)),
            }
            if arm in w.SOURCE and report[ORDINARY] != original[arm]:
                raise ValueError("Changed original scores")
        data[arm] = report
    for k in w.SOURCE:
        print("Verified predictions", k, predictions(data, k), flush=True)
    if config() != cfg:
        raise ValueError("Changed inputs")
    s.c.save(SCORE, cfg, data, checked)


def job():
    from campaign import Work

    return Work(
        "head-first-score",
        SCORE,
        ("./torch-run", "dense_head_first_score.py"),
        (f.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
