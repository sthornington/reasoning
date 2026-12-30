"""Check sensitivity to the number of scored positions and to suffix content."""

import math
import os
import subprocess
from statistics import mean

import dense_decision_files as files
import dense_stage as s
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

v, d = s.v, s.d
ROOT = s.ROOT
CPP = ROOT / "prefix.cpp"
EXE = ROOT / "prefix"
DONE = ROOT / "prefix.json"
MODES = (0, 1, 2, 3, 0)
LABELS = ("Two outputs", "Swap later verdict", "Verdict only", "Truncate", "Repeat two")


def source():
    code = v.source(True)
    # Keep the decoder, memory clearing, adapter, model and runtime flags identical.
    replacements = [
        (
            'check(next==0,"Physical replay only"); std::cout<<mask;',
            'check(next>=0 && next<4,"Unknown condition"); std::cout<<next;',
        ),
        (
            "for (int i=0;i<x.n;++i) {",
            "for (int i=0;i<(next==3 ? x.at[0]+1 : x.n);++i) {",
        ),
        (
            "llama_batch_ext_add_token(batch,0,x.tokens[i])",
            f"llama_batch_ext_add_token(batch,0,(next==1 && i==x.at[0]+1) ? {s.data.YES + s.data.NO}-x.tokens[i] : x.tokens[i])",
        ),
        ("i==x.at[0] || i==x.at[1]", "i==x.at[0] || (next<2 && i==x.at[1])"),
        ("for (int j=0;j<2;++j) {", "for (int j=0;j<1;++j) {"),
        ("llama_get_logits_ith(ctx,j-2)", "llama_get_logits_ith(ctx,next<2 ? -2 : -1)"),
    ]
    for old, new in replacements:
        if code.count(old) != 1:
            raise ValueError("Check the native reader")
        code = code.replace(old, new)
    return code


def config():
    st = s.checked(s.UNIFORM)
    if CPP.read_text() != source():
        raise ValueError("Changed replay harness")
    return {
        "version": 1,
        "baseline": st,
        "source": checksum(CPP),
        "exe": checksum(EXE),
        "profiles": list(MODES),
        "catalog": digest(s.data.checked()),
        "scan": read(v.marker("fit"))["digest"],
        "separate": read(files.REPLAY)["digest"],
    }


def decode(raw):
    out = []
    for condition, line in zip(MODES, raw.splitlines(), strict=True):
        head, *vals = line.split()
        if int(head) != condition or len(vals) != 128 * 3:
            raise ValueError("Incomplete replay")
        out.append(
            [
                [int(vals[i]), float(vals[i + 1]), float(vals[i + 2])]
                for i in range(0, len(vals), 3)
            ]
        )
    return out


def validate(groups, original):
    if len(groups) != len(MODES) or groups[0] != original or groups[-1] != original:
        raise ValueError("Baseline did not reproduce")
    for group in groups:
        if len(group) != 128 or any(
            p not in (s.data.YES, s.data.NO)
            or not math.isfinite(loss)
            or loss < 0
            or not math.isfinite(gap)
            or (gap > 0) != (p == s.data.YES)
            for p, loss, gap in group
        ):
            raise ValueError("Invalid score")
    return groups


def checked(path=DONE):
    doc = read(path)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Invalid prefix controls")
    v.checked("fit")
    original = read(v.marker("fit"))["values"][0][1] + files.validate()[d.PACKED]
    return validate(doc["data"], [r[:3] for r in original])


def run():
    if DONE.is_file():
        checked()
        return
    CPP.write_text(source())
    v.m.build.build(CPP, EXE)
    cfg = config()
    base = s.path(s.UNIFORM)
    adapter = s.t.trained.path("plain")

    def verify():
        if (
            checksum(base) != cfg["baseline"]["config"]["model"]
            or checksum(adapter) != cfg["baseline"]["config"]["adapter"]
        ):
            raise ValueError("Changed model or adapter")

    verify()
    rows = [x for split in s.data.checked() for x in split]
    if not all(
        active and ids[i + 1] == y and y in (s.data.YES, s.data.NO)
        for active, ids, i, y, _ in rows
    ):
        raise ValueError("Invalid suffix")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(s.t.search.c.m.runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = DONE.with_suffix(".log")
    with log.open("wb") as stream:
        raw = subprocess.run(
            [EXE, base, adapter, d.ROOT],
            input=v.m.payload(rows, MODES),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=stream,
            check=True,
        ).stdout
    verify()
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete GPU replay")
    out = decode(raw)
    temp = DONE.with_suffix(".pending")
    write(temp, {"config": cfg, "data": out, "digest": digest(out)})
    checked(temp)
    temp.replace(DONE)
    print("Verified", len(rows), "verdicts under", len(out), "profiles", flush=True)


def job():
    from campaign import Work

    return Work(
        "verdict-position-controls",
        DONE,
        (*d.job().command[:-2], "dense_prefix.py"),
        (s.marker(s.RESET), files.REPLAY),
    )


def report(baseline):
    if not DONE.is_file():
        return []
    records = checked()
    shift = s.bias.learned()
    table = []
    for j, targets in enumerate(s.data.checked()):
        at = slice(64 * j, 64 * (j + 1))
        # Match the 64 verdict openings only, skipping lookups and citations.
        cut = baseline[j * s.COUNT : j * s.COUNT + 64]
        for label, group in zip(LABELS, records, strict=True):
            values = group[at]
            _, right, ordered, _ = s.bias.counts(values, targets, 0)
            pairs, biased, _, _ = s.bias.counts(values, targets, shift)
            changes = [
                abs(a[2] - b[2]) for a, b in zip(values, records[0][at], strict=True)
            ]
            delta = [
                abs(row[2] - (vec[-4] - vec[-3]))
                for row, vec in zip(values, cut, strict=True)
            ]
            table.append(
                row(
                    ("Fit", "Check")[j],
                    label,
                    right,
                    ordered,
                    biased,
                    pairs,
                    sum(x > 1e-9 for x in changes),
                    f"{mean(changes):.5f}",
                    f"{max(changes):.5f}",
                    f"{max(delta):.5f}",
                )
            )
    return [
        "### Does the scoring layout change a verdict margin?",
        "",
        "The [position control](ACTIVATIONS.md#does-asking-for-two-outputs-change-the-earlier-logits) keeps the model and the prefix fixed. Two outputs reads the verdict and the final digit in one pass. Swap changes only the later YES or NO token. Verdict only leaves the entire suffix in place and requests a single output. Truncate also removes the suffix. Shift adds the [same fitted NO offset](reports/cognition.md#would-a-single-change-to-the-verdict-threshold-suffice) to the recorded logits. Differences compare the YES minus NO gap with Two outputs. Tap compares with a separate capture of the final activation using the prefix alone.",
        "",
        "| Set | Layout | Correct /64 | Ordered /32 | Shift /64 | Shift pairs /32 | Gaps changed /64 | Mean absolute | Maximum | Max vs tap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    run()
