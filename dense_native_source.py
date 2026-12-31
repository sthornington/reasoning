"""Test whether the recipient's own attention output assists or suppresses copying."""

import struct
import sys
from pathlib import Path

import dense_digit_head_report as earlier
from binding_portable import checksum
from followups import row
from width_study import read

exp, tap, data = earlier.experiment, earlier.tap, earlier.data
RULES = ("unchanged", "opposite month", "reflected", "zero", "double")
SITES = ((18, 9), (18, 8))
START = "**Does the compact head itself inhibit the selected reading?**"
FMT = struct.Struct("<128f")


def root(head):
    if (18, head) not in SITES:
        raise ValueError("Unknown site")
    return data.ROOT / ("native-" + str(head))


def marker(head):
    return root(head) / "results.json"


def cfg(head):
    if exp.pick.checked()[0][:2] != [18, 9]:
        raise ValueError("Different original experiment")
    return {
        "study": checksum(Path(__file__)),
        "site": [18, head],
        "program": tap.setup(tap.PEAK)[0],
        "original": read(tap.marker(tap.PEAK))["digest"],
        "diagnosis": read(exp.marker(0))["digest"],
    }


def perturb(query, other, output):
    if not len(query) == len(other) == len(output) == tap.D:
        raise ValueError("Wrong head dimensions")
    return [
        other,
        [2 * x - y for x, y in zip(query, other, strict=True)],
        [0.0] * tap.D,
        [2 * x for x in output],
    ]


def checked(head, path=None):
    result = tap.c.load(path or marker(head), cfg(head))
    rows = tap.verify(result["rows"], data.N * len(RULES))
    if rows[::5] != tap.checked(tap.PEAK)["rows"]:
        raise ValueError("Original scores do not replay")
    return {rule: rows[i::5] for i, rule in enumerate(RULES)}


def run(head):
    if marker(head).is_file():
        return checked(head)
    cfg0 = cfg(head)
    _, files = tap.setup(tap.PEAK)
    root(head).mkdir(parents=True, exist_ok=True)
    patch = root(head) / "test.bin"
    tap.checked(tap.PEAK)
    with tap.trace(tap.PEAK).open("rb") as bank, patch.open("wb") as out:

        def get(i, offset=0):
            start = ((i * tap.L + 18) * tap.WIDTH + offset + head * tap.D) * 4
            bank.seek(start)
            return FMT.unpack(bank.read(FMT.size))

        for i in range(data.N):
            for vector in perturb(get(i), get(i ^ 2), get(i, tap.Q + 3 * tap.K)):
                out.write(FMT.pack(*vector))
    rows = tap.forward(
        tap.PEAK,
        files,
        root(head) / "empty.bin",
        root(head) / "patch.log",
        (patch, 18, head),
    )
    tap.c.save(marker(head), cfg0, {"rows": rows}, lambda p: checked(head, p))
    print("Verified native output tests and restoration", head, flush=True)


def decision(values, reference, ids):
    unchanged = values["unchanged"]
    zero, double = values["zero"], values["double"]
    up, down = earlier.contrast(zero, unchanged, ids, 3)[2:]
    high, low = earlier.contrast(double, unchanged, ids, 3)[2:]

    def count(scores):
        return sum(scores[j][0] for j in ids)

    return (
        up > down
        and low > high
        and count(zero) > count(unchanged) > count(double)
        and count(zero) > count(reference["zero"])
    )


def report():
    if not any(marker(h).exists() for _, h in SITES):
        return []
    inputs = data.checked()
    outputs = {}
    rows = []
    for _, head in SITES:
        if not marker(head).is_file():
            continue
        values = {k: earlier.outcomes(inputs, v) for k, v in checked(head).items()}
        outputs[head] = values
        for part, split in enumerate(earlier.SPLITS):
            for kind in earlier.KINDS:
                ids = earlier.group(inputs, part, kind)
                for name, a in values.items():
                    rows.append(
                        row(
                            head,
                            split,
                            kind,
                            name,
                            len(ids),
                            *earlier.describe(a, ids),
                            *earlier.contrast(a, values["unchanged"], ids, 3),
                        )
                    )
    status = "The adjacent head control is pending."
    if len(outputs) == 2:
        passed = [
            decision(outputs[9], outputs[8], earlier.group(inputs, i, "same"))
            for i in range(2)
        ]
        status = (
            "Head 9 passed both diagnostic checks."
            if all(passed)
            else "Head 9 failed the joint diagnostic requirement."
        )
    return [
        START
        + " [Change one native head in layer 18](ACTIVATIONS.md#does-head-189-inhibit-the-reading-in-the-compact-model) at the last position only. Opposite month uses Peak's other query and Reflected moves equally far in the reverse direction. Zero and Double change the mixed output. Correct, Cutoff, Both and the two margins have the same definitions as above. Up and Down count individual increases and decreases in the margin against the cutoff relative to the current head. Better and Worse count station means. "
        + status,
        "",
        "| Head | Split | Panel | Intervention | N | Correct | Cutoff | Both | Reading | Cutoff gap | Up | Down | Better | Worse |",
        "|---|---|---|---|" + "---:|" * 10,
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for _, head in SITES:
        yield Work(
            "native-source-" + str(head),
            marker(head),
            (*tap.cap.d.CMD[:-1], "dense_native_source.py", str(head)),
            (exp.marker(0), tap.marker(tap.PEAK)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]))
