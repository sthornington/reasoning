"""Test the upper bound from restoring only the initial attention computation."""

import math
import os
import subprocess
import sys
from pathlib import Path

import dense_stream_path_report as live
from binding_portable import checksum
from followups import row
from width_study import read

path, p, c = live.path, live.p, live.c
ROOT = path.ROOT / "entry"
INSERT = Path(__file__).with_suffix(".cpp")
READY = ROOT / "record.json"
POSITIONS = ROOT / "positions.bin"
ORDER = ("self", "parent", "shift", "restore")
START = "**How far does a reset after the first attention operation travel?**"


def marker(k, arm):
    if k not in live.fold.LAYOUTS or arm not in ORDER:
        raise ValueError("Unknown entry intervention")
    return ROOT / (k + "-" + arm + ".json")


def source(wide):
    code = c.trace.source() if wide else path.source()
    edits = {
        "struct Capture {": INSERT.read_text() + "\nstruct Capture {",
        "check(argc == 5,": "check(argc == 8,",
        "    int threads =": "    entry.open(argv[5], argv[6], argv[7]);\n    int threads =",
        "        state.count = 0;": "        entry.tokens=n; entry.visits=0;\n        state.count = 0;",
        "        ggml_backend_tensor_get(t, tap.last": "        if (s==0) entry.apply(t);\n        ggml_backend_tensor_get(t, tap.last",
        "        auto *p = llama_get_logits_ith": '        check(entry.visits==1, "No first boundary");\n        auto *p = llama_get_logits_ith',
        "    raw.close();": "    entry.close();\n    raw.close();",
    }
    for pattern, replacement in edits.items():
        if code.count(pattern) != 1:
            raise ValueError("Changed tracer at " + pattern)
        code = code.replace(pattern, replacement)
    return code


def program(wide):
    return ROOT / ("intact" if wide else "narrow")


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for wide in (True, False):
        exe = program(wide)
        src = exe.with_suffix(".cpp")
        src.write_text(source(wide))
        c.trace.v.runner.BUILD.build(src, exe)


def launch(k, arm, tmp):
    wide = arm == "record"
    model, adapter = p.paths(k)
    ids = c.d.inputs()[-path.CHECK :]
    histories = ids + ids[::64]
    payload = (
        str(len(histories))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in histories)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = tmp.with_suffix(".log")
    with log.open("wb") as err:
        subprocess.run(
            [
                program(wide),
                model,
                adapter,
                tmp,
                "4",
                arm,
                POSITIONS,
                str(-1 if wide else p.EXPECTED[k]),
            ],
            input=payload,
            text=True,
            env=env,
            stderr=err,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing offload")
    path.repeats(tmp, path.CHECK, c.trace.STRIDE if wide else path.STRIDE)


def settings():
    bins = []
    for wide in (True, False):
        exe = program(wide)
        if exe.with_suffix(".cpp").read_text() != source(wide):
            raise ValueError("Different runtime")
        bins.append(checksum(exe))
    return {
        "code": checksum(Path(__file__)),
        "callback": checksum(INSERT),
        "bins": bins,
        "parent": read(path.READY)["digest"],
        "replay": path.settings(),
        "metric": checksum(Path(live.__file__)),
    }


def byte_count():
    ids = c.d.inputs()[-path.CHECK :]
    return sum(map(len, ids + ids[::64])) * 4 * p.FULL


def ready(file=READY, verify=False):
    data = c.load(file, settings())
    if (
        POSITIONS.stat().st_size != byte_count()
        or data["bytes"] != byte_count()
        or (verify and checksum(POSITIONS) != data["sha256"])
    ):
        raise ValueError("Changed positions")
    return data


def record():
    if READY.exists():
        return ready(verify=True)
    path.ready()
    c.verify_source()
    build()
    tmp = READY.with_suffix(".partial")
    cfg = settings()
    launch(p.BASE, "record", tmp)
    if checksum(tmp) != path.ready()["sha256"]:
        raise ValueError("Changed parent on check histories")
    tmp.unlink()
    c.save(
        READY,
        cfg,
        {"bytes": POSITIONS.stat().st_size, "sha256": checksum(POSITIONS)},
        ready,
    )
    print("Verified all first layer positions", flush=True)


def config(k, arm):
    marker(k, arm)
    return {
        "settings": settings(),
        "record": read(READY)["digest"],
        "group": p.EXPECTED[k],
        "arm": arm,
        "baseline": read(path.marker(k, live.BASE))["digest"],
    }


def checked(k, arm, file=None):
    data = c.load(file or marker(k, arm), config(k, arm))
    raw = marker(k, arm).with_suffix(".bin")
    if (
        raw.stat().st_size != path.STRIDE * path.CHECK
        or checksum(raw) != data["sha256"]
    ):
        raise ValueError("Corrupt position replay")
    return data


def run(k, arm):
    dest = marker(k, arm)
    if dest.exists():
        return checked(k, arm)
    ready(verify=True)
    cfg = config(k, arm)
    p.verify(k)
    path.checked(k, live.BASE)
    tmp = dest.with_suffix(".partial")
    launch(k, arm, tmp)
    orig = path.marker(k, live.BASE).with_suffix(".bin")
    with orig.open("rb") as ref, tmp.open("rb") as out, c.BINARY.open("rb") as full:
        ref.seek((path.N - path.CHECK) * path.STRIDE)
        full.seek((path.N - path.CHECK) * c.trace.STRIDE)
        moved = False
        for _ in range(path.CHECK):
            x, y, z = (
                ref.read(path.STRIDE),
                out.read(path.STRIDE),
                full.read(c.trace.STRIDE),
            )
            n = 4 * p.WIDTH
            if arm in ("self", "restore") and x != y:
                raise ValueError("Control changed student")
            ptr = 4 * p.EXPECTED[k] * p.CUT
            if arm == "parent" and y[:n] != z[:ptr] + z[ptr + 4 * p.CUT : p.FULL * 4]:
                raise ValueError("Parent first read not restored")
            moved |= x[n:] != y[n:]
        if moved != (arm in ("parent", "shift")):
            raise ValueError("Unexpected downstream change")
    p.verify(k)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(
        dest,
        cfg,
        {"sha256": checksum(dest.with_suffix(".bin"))},
        lambda fp: checked(k, arm, fp),
    )
    print("Verified first-layer replay", k, arm, flush=True)


def score_file(k):
    marker(k, "self")
    return ROOT / (k + "-decision.json")


def test_config(k):
    return {
        "spec": config(k, "parent"),
        "inputs": [read(marker(k, m))["digest"] for m in ORDER],
    }


def compare(rows):
    if set(rows) != set(ORDER):
        raise ValueError("Missing replay control")
    for state in rows.values():
        error = state["error"]
        if (
            len(error) != 8
            or not all(math.isfinite(x) and x <= 1 for x in error)
            or any(
                type(state[q]) != int or not 0 <= state[q] <= 256
                for q in ("matched", "gained", "lost")
            )
        ):
            raise ValueError("Invalid paired scores")
    before = rows["self"]
    if (
        before != rows["restore"]
        or any(before["error"])
        or before["gained"]
        or before["lost"]
    ):
        raise ValueError("Changed replay")
    if any(
        w["matched"] != before["matched"] + w["gained"] - w["lost"]
        or w["lost"] > before["matched"]
        or w["gained"] > 256 - before["matched"]
        for w in rows.values()
    ):
        raise ValueError("Inconsistent agreement")
    good, bad = rows["parent"], rows["shift"]
    return [
        all(good["error"][i] > max(0, bad["error"][i]) for i in range(4, 8)),
        good["matched"] > max(before["matched"], bad["matched"]),
    ]


def scored(k, file=None):
    data = c.load(file or score_file(k), test_config(k))
    if compare(data["rows"]) != data["decision"]:
        raise ValueError("Changed decision")
    return data


def summarize(k):
    import numpy as np

    if score_file(k).exists():
        return scored(k)
    c.checked()
    cfg = test_config(k)
    for arm in ORDER:
        checked(k, arm)
    ref = path.winners(c.BINARY, c.trace.STRIDE, path.N - path.CHECK)

    def winners(arm):
        now = path.winners(marker(k, arm).with_suffix(".bin"), path.STRIDE, 0)
        return {i for i, (x, y) in enumerate(zip(ref, now, strict=True)) if x == y}

    def end(file, stride, n, width):
        mapped = np.memmap(file, dtype="<f4", mode="r", shape=(n, stride // 4))
        return mapped[-path.CHECK :, 52 * width : 53 * width].astype(float)

    gold = p.keep(end(c.BINARY, c.trace.STRIDE, path.N, p.FULL), 1, p.EXPECTED[k])
    states = {
        arm: end(marker(k, arm).with_suffix(".bin"), path.STRIDE, path.CHECK, p.WIDTH)
        for arm in ORDER
    }
    original = winners("self")
    if len(original) != path.checked(k, live.BASE)["matched"]:
        raise ValueError("Original winner count changed")
    data = {}
    for arm, x in states.items():
        current = winners(arm)
        data[arm] = {
            "error": live.metrics(gold, states["self"], x),
            "matched": len(current),
            "gained": len(current - original),
            "lost": len(original - current),
        }
    packet = {"rows": data, "decision": compare(data)}
    c.save(score_file(k), cfg, packet, lambda tmp: scored(k, tmp))
    print(
        "Verified effect of first-layer substitution", k, packet["decision"], flush=True
    )


def report():
    rows = []
    for k in live.fold.LAYOUTS:
        if not score_file(k).exists():
            continue
        doc = scored(k)
        for arm in ORDER:
            d = doc["rows"][arm]
            passed = (
                ("yes" if all(doc["decision"]) else "no") if arm == "parent" else "—"
            )
            rows.append(
                row(
                    p.EXPECTED[k],
                    arm,
                    d["matched"],
                    d["gained"],
                    d["lost"],
                    *(f"{100 * q:.3f}" for q in d["error"]),
                    passed,
                )
            )
    if not rows:
        return []
    return [
        START
        + " [Intervene at all token positions after the first attention operation](ACTIVATIONS.md#can-repairing-only-the-first-attention-layer-protect-the-rest-of-the-model). The error columns give percent of squared error removed at the final normalized read. Match counts agreements with the parent's next token out of 256. Gained and Lost refer to that agreement. This test uses a donor on fixed histories.",
        "",
        "| Group | Fit | Match | Gained | Lost | Prompt | Half | End | Tool | Prompt change | Half change | End change | Tool change | Pass |",
        "|---:|---|" + "---:|" * 11 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    command = (*c.d.job().command[:-2], "dense_stream_entry.py")
    yield Work("stream-entry-record", READY, (*command, "record"), (path.READY,))
    for arm in ORDER:
        for k in live.fold.LAYOUTS:
            needs = [READY, live.marker(k), path.marker(k, live.BASE)]
            needs.extend(marker(k, a) for a in ORDER[: ORDER.index(arm)])
            yield Work(
                "stream-entry-" + k + "-" + arm,
                marker(k, arm),
                (*command, k, arm),
                tuple(needs),
            )
    for k in live.fold.LAYOUTS:
        yield Work(
            "stream-entry-score-" + k,
            score_file(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--stream-entry-score",
                k,
            ),
            tuple(marker(k, a) for a in ORDER),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 3:
            run(*sys.argv[1:])
        elif sys.argv[1] == "record":
            record()
        else:
            summarize(sys.argv[1])
