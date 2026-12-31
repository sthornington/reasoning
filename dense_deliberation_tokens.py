"""Decompose first-word competition and teacher-forced citation damage."""

import subprocess
import sys
from pathlib import Path

import dense_deliberation_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, d, b, c = t.fit, t.d, t.b, t.c
ARMS = (f.BASE, f.LONG, f.PAD, f.FREE)
YES, NO = d.narrow.a.IDS[:2]
N = b.cases.COUNT
H = 2 * d.GUARD


def marker(k, arm):
    if k not in d.FILES or arm not in ARMS:
        raise ValueError("Invalid measurement")
    return d.ROOT / k / "tokens" / (arm + ".json")


def trace(k):
    return marker(k, f.BASE).with_suffix(".bin")


def target(q):
    tail = f" {q['card']} {q['value'] / 10:.1f}"
    answer = [{"YES": YES, "NO": NO}[q["gold"]], *(1000 + ord(s) for s in tail), 2]
    if len(answer) != 10:
        raise ValueError("Different grammar")
    return answer


def prompts():
    inputs = b.cases.checked()
    controls = d.CALIB.inputs()
    examples = list(b.cases.cases())
    extra = []
    for i, (q, (tokens, correct)) in enumerate(zip(examples, inputs, strict=True)):
        ans = target(q)
        j = 1 + i % 9
        if ans[0] != correct:
            raise ValueError("Different label")
        extra.append([tokens + ans[:j], ans[j]])
    rows = [*inputs, *controls, *extra]
    if (len(inputs), len(controls)) != (N, H) or len(
        {tuple(x) for x, _ in rows}
    ) != len(rows):
        raise ValueError("Incomplete or duplicate histories")
    return rows


def setup(k, arm):
    spec, paths = t.layout(k, arm, t.BOUND)
    cap, _ = d.spec(k)
    rows = prompts()
    return (
        {
            "file": k,
            "arm": arm,
            "program": checksum(Path(__file__)),
            "capture": cap,
            "layout": spec,
            "observed": read(d.marker(k))["digest"],
            "inputs": digest(rows),
        },
        paths,
        rows,
    )


def parse(inputs, scores):
    binary, correct, valid = set(), set(), set()
    for i, ((seq, expected), (n, top, values)) in enumerate(
        zip(inputs, scores, strict=True)
    ):
        if n != len(seq):
            raise ValueError("Wrong input length")
        if i < N:
            if (YES if values[0] > values[1] else NO) == expected and values[
                0
            ] != values[1]:
                binary.add(i)
            if top in (YES, NO):
                valid.add(i)
        if top == expected:
            correct.add(i)
    split = [
        ("fit", 0, d.TRAIN),
        ("check", d.TRAIN, N),
        ("protected", N, N + d.GUARD),
        ("other", N + d.GUARD, N + H),
        ("fit suffix", N + H, N + H + d.TRAIN),
        ("check suffix", N + H + d.TRAIN, 2 * N + H),
    ]
    return {
        key: (binary & span, valid & span, correct & span)
        for key, start, end in split
        if (span := set(range(start, end)))
    }


def checked(k, arm, path=None):
    cfg, _, rows = setup(k, arm)
    data = c.load(path or marker(k, arm), cfg)
    scored = data["scores"]
    if arm == f.BASE:
        if trace(k).stat().st_size != 4 * len(rows) * (d.width(k) + d.DIM) or data[
            "trace"
        ] != checksum(trace(k)):
            raise ValueError("Different trace")
        if scored[: d.TRAIN] + scored[N : N + d.GUARD] != d.checked(k)["scores"]:
            raise ValueError("Original measurements did not replay")
    return parse(rows, scored)


def run(k, arm):
    path = marker(k, arm)
    if path.is_file():
        return checked(k, arm)
    path.parent.mkdir(exist_ok=True, parents=True)
    cfg, files, rows = setup(k, arm)
    payload = f"{len(rows)} {int(arm == f.BASE)}\n" + "".join(
        f"-{len(seq)}\n" + " ".join(map(str, seq)) + "\n" for seq, _ in rows
    )
    tmp, log = path.with_suffix(".partial"), path.with_suffix(".log")
    with log.open("wb") as err:
        raw = subprocess.check_output(
            [d.executable(k), *files, tmp, "gpu"],
            input=payload.encode(),
            stderr=err,
            env=t.e.m.p.env(),
        )
    scores = d.narrow.a.decode(raw, len(rows))
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing offload")
    data = {"scores": scores}
    if arm == f.BASE:
        tmp.replace(trace(k))
        data["trace"] = checksum(trace(k))
    else:
        tmp.unlink()
    c.save(path, cfg, data, lambda p: checked(k, arm, p))
    print(
        "Verified tokens",
        k,
        arm,
        {label: list(map(len, sets)) for label, sets in parse(rows, scores).items()},
        flush=True,
    )


def jobs():
    from campaign import Work

    for arm in ARMS:
        for k in d.FILES:
            required = [t.marker(k, arm, t.BOUND)]
            if arm != f.BASE:
                required.append(marker(k, f.BASE))
            yield Work(
                f"verdict-tokens-{k}-{arm}",
                marker(k, arm),
                (*d.CMD[:-1], "dense_deliberation_tokens.py", k, arm),
                tuple(required),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
