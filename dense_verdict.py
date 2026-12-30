"""Select real three-bit edits by their effect on the hardest matched decisions."""

import os
import random
import subprocess
import sys
from statistics import mean

import dense_decisions as data
import dense_select as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m, t, d = s.m, s.t, s.d
ROOT = data.ROOT
CHOICE = ROOT / "choice.json"
PANEL = "4ff35f935d6dcd79cde9d83ae42d7d8eb83549b0ca30264ce0a35b26e8aeec8e"
SEED = 317151
CPP = ROOT / "verdict.cpp"
EXE = ROOT / "verdict"


def marker(split):
    if split not in m.SPLITS:
        raise ValueError("Unknown split")
    return ROOT / (split + ".json")


def source(physical=False):
    body = s.reader_source() if physical else m.CPP.read_text()
    needle = "score(p,x.gold[j]);"
    if body.count(needle) != 1:
        raise ValueError("Review changed logit reader")
    return body.replace(
        needle,
        needle
        + f"""
                if (j==0) std::cout<<' '<<(double(p[{data.YES}])-double(p[{data.NO}]));""",
    )


def decode(line):
    cols = line.split()
    if len(cols) != 321:
        raise ValueError("Wrong verdict width")
    values = []
    for j in range(1, len(cols), 5):
        token, loss, gap, digit, cost = cols[j : j + 5]
        values.append([int(token), float(loss), float(gap), int(digit), float(cost)])
    return [int(cols[0]), validate_values(values)]


def validate_values(values):
    if len(values) != 64:
        raise ValueError("Missing history")
    for pred, loss, gap, digit, cost in values:
        if not (
            0 <= pred < 131072
            and 0 <= digit < 131072
            and 0 <= loss < 1e4
            and 0 <= cost < 1e4
            and -1e4 < gap < 1e4
            and (pred != data.YES or gap >= 0)
            and (pred != data.NO or gap <= 0)
        ):
            raise ValueError("Invalid predictions")
    return values


def summarize(values, rows):
    """Return per-family risks, sensitivity and accuracy prior to averaging."""
    validate_values(values)
    if len(rows) != 64:
        raise ValueError("Incomplete panel")
    risk = []
    families = []
    for i in range(0, 64, 8):
        obs = values[i : i + 8]
        right = [
            int(a[0] == row[3]) for a, row in zip(obs, rows[i : i + 8], strict=True)
        ]
        copy = sum(a[3] == row[4] for a, row in zip(obs, rows[i : i + 8], strict=True))
        # Reverse the gap for "less than" so a positive change always tracks
        # an increase in the measured value. Report absolute distractor movement.
        shifts = []
        noise = []
        pairs = 0
        for j, sign in ((0, -1), (4, 1)):
            a, b, c, e = [sign * x[2] for x in obs[j : j + 4]]
            shifts.extend([c - a, e - b])
            noise.extend([abs(b - a), abs(e - c)])
            pairs += sum(right[k] * right[k + 2] for k in (j, j + 1))
        losses = [x[1] for x in obs]
        risk.append(mean(max(losses[j : j + 4]) for j in (0, 4)))
        families.append(
            {
                "correct": sum(right),
                "pairs": pairs,
                "digit": copy,
                "loss": mean(losses),
                "relevant": mean(shifts),
                "other": mean(noise),
                "risk": risk[-1],
            }
        )
    return risk, families


def selection(stats):
    choice = m.selection(stats)
    choice["random"] = sorted(random.Random(SEED).sample(range(26), 8))
    return choice


def validate(values, rows, masks):
    if tuple(a for a, _ in values) != tuple(masks):
        raise ValueError("Different signed interventions")
    if values[0] != values[-1] or values[27] != values[-2]:
        raise ValueError("Restoration failed")
    return [summarize(v, rows) for _, v in values]


def chosen():
    record = read(CHOICE)
    if record["digest"] != read(marker("fit"))["digest"] or record[
        "selection"
    ] != selection(checked("fit")):
        raise ValueError("Different verdict selection")
    return record["selection"]


def masks(split):
    if split == "fit":
        return m.MASKS
    selected = chosen()
    return (
        *m.MASKS[:-2],
        *(m.mask(selected[k]) for k in ("top", "bottom", "random")),
        *m.MASKS[-2:],
    )


def config(split):
    if CPP.read_text() != source() or digest(data.checked()) != PANEL:
        raise ValueError("New inputs or executable")
    return {
        "version": 1,
        "split": split,
        "panel": PANEL,
        "seed": SEED,
        "masks": list(masks(split)),
        "design": read(data.INPUTS)["design"],
        "weights": read(t.edits.DONE)["digest"],
        "base": d.packed()["model"],
        "source": checksum(CPP),
        "exe": checksum(EXE),
        "adapter": t.trained.checked()["plain"]["sha256"],
        "runtime": t.search.c.m.runtime.checked(),
    }


def checked(split, file=None):
    doc = read(file or marker(split))
    if doc["config"] != config(split) or digest(doc["values"]) != doc["digest"]:
        raise ValueError("Changed decision records")
    return validate(
        doc["values"], data.checked()[m.SPLITS.index(split)], doc["config"]["masks"]
    )


def measure(executable, model, rows, conditions, log):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.search.c.m.runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with (
        log.open("wb") as err,
        subprocess.Popen(
            [executable, model, t.trained.path("plain"), d.ROOT],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as process,
    ):
        process.stdin.write(m.payload(rows, conditions))
        process.stdin.close()
        values = []
        for line in process.stdout:
            values.append(decode(line))
            print("Measured", len(values), "of", len(conditions), flush=True)
        if (
            process.wait() != 0
            or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        ):
            raise ValueError("Native execution failed")
    return values


def run(split):
    dest = marker(split)
    if not dest.exists():
        if split == "fit":
            CPP.write_text(source())
            m.build.build(CPP, EXE)
        cfg = config(split)
        m.verify(cfg)
        raw = measure(
            EXE,
            d.model(d.PACKED),
            data.checked()[m.SPLITS.index(split)],
            cfg["masks"],
            dest.with_suffix(".log"),
        )
        m.verify(cfg)
        tmp = dest.with_suffix(".pending")
        write(tmp, {"config": cfg, "values": raw, "digest": digest(raw)})
        checked(split, tmp)
        tmp.replace(dest)
    stats = checked(split)
    if split == "fit":
        doc = {"digest": read(dest)["digest"], "selection": selection(stats)}
        if CHOICE.exists() and read(CHOICE) != doc:
            raise ValueError("Cannot overwrite different selection")
        tmp = CHOICE.with_suffix(".pending")
        write(tmp, doc)
        tmp.replace(CHOICE)
        print("Frozen", chosen()["top"])
    for i in [0, 27] if split == "fit" else [0, 27, 54, 55, 56]:
        print(
            "Condition",
            i,
            "risk",
            mean(stats[i][0]),
            "correct",
            sum(r["correct"] for r in stats[i][1]),
        )


def jobs():
    from campaign import Work

    yield Work(
        "verdict-inputs",
        data.INPUTS,
        ("./torch-run", "dense_decisions.py"),
        (t.trained.DONE,),
    )
    for split in m.SPLITS:
        prereqs = (
            s.REPLAY,
            t.marker(d.BACK, "tools"),
            data.INPUTS,
            t.edits.DONE,
            t.trained.DONE,
        )
        if split == "check":
            prereqs += (CHOICE, marker("fit"))
        yield Work(
            "verdict-switch-" + split,
            CHOICE if split == "fit" else marker(split),
            (*d.job().command[:-2], "dense_verdict.py", split),
            prereqs,
        )


if __name__ == "__main__":
    run(sys.argv[1])
