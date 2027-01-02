"""Test the locked feed-forward edits on the remaining calibration subjects."""

import math
from pathlib import Path
from statistics import fmean

import dense_three_group_exchange as screen
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
READY = screen.ROOT / "repeat.json"
s = isolated(screen)
s.SUBJECTS = tuple(u for u in range(24) if u not in screen.SUBJECTS)
ORDER = screen.ARMS[:-1]
N = 16 * 16


def config():
    return {
        "source": checksum(SCRIPT),
        "screen": read(screen.READY)["digest"],
        "replay": screen.spec(),
        "subjects": list(s.SUBJECTS),
        "prefixes": digest(s.inputs()),
    }


def offset(training, arm):
    if arm not in ORDER:
        raise ValueError("Invalid substitution")
    return fmean(
        x[0] - y[0]
        for x, y in zip(training["parent"][:64], training[arm][2][:64], strict=True)
    )


def measure(reference, values, k, bias=0.0):
    if k not in range(3) or (k != 0 and bias):
        raise ValueError("Offset only applies to the single projection")
    a = [v[k] for v in reference]
    b = [v[k] + bias for v in values]
    if len(a) != N or len(b) != N or not all(map(math.isfinite, a + b)):
        raise ValueError("Missing replication scores")

    def pairs(rows):
        return {j for j in range(0, N, 2) if rows[j] > 0 > rows[j + 1]}

    prev, now = pairs(a), pairs(b)
    error = [x - y for x, y in zip(a, b, strict=True)]
    rms = lambda seq: math.sqrt(fmean(x * x for x in seq))
    sides = list(zip(error[::2], error[1::2], strict=True))
    gap = rms(x - y for x, y in sides)
    mid = rms((x + y) / 2 for x, y in sides)
    total = rms(error)
    if not math.isclose(total**2, mid**2 + gap**2 / 4, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Invalid decomposition")
    return [gap, mid, total, len(prev), len(now), len(prev - now), len(now - prev)]


def validate(data, training, complete):
    if (
        "parent" not in data
        or not data.keys() <= {"parent", *ORDER}
        or (complete and data.keys() != {"parent", *ORDER})
    ):
        raise ValueError("Wrong set of matched comparisons")
    for arm in data.keys() - {"parent"}:
        if data[arm][:2] != training[arm][:2]:
            raise ValueError("Edit changed")
        for k in range(3):
            measure(data["parent"], data[arm][2], k)
    return data


def checked(file=READY):
    return validate(s.STORE.load(file, config()), screen.checked(), True)


def run():
    if READY.exists():
        return checked()
    spec = config()
    training = screen.checked()
    temp = READY.with_suffix(".progress")

    def partial(p):
        return validate(s.STORE.load(p, spec), training, False)

    data = partial(temp) if temp.exists() else {"parent": s.reference()}
    if data["parent"] != s.reference():
        raise ValueError("Changed calibration reference")
    for arm in ORDER:
        if arm not in data:
            data[arm] = s.replay(training[arm][0])
            s.STORE.save(temp, spec, data, partial)
        print(
            "Verified",
            arm,
            "remaining subjects",
            measure(data["parent"], data[arm][2], 0),
            flush=True,
        )
    checked(temp)
    temp.replace(READY)


def job():
    from campaign import Work

    return Work(
        "ffn-exchange-repeat",
        READY,
        ("flock", ".local/operator-depth.lock", "python3", "-B", "-u", SCRIPT.name),
        (screen.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
