"""Measure the same tied output row before, during and after evidence-based decisions."""

import os
import subprocess
import sys
from itertools import pairwise, product

import dense_bias as bias
import rule_vote_gpu as gpu
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v, t, d = bias.v, bias.t, bias.d
data = v.data
ROOT = data.ROOT / "stage"
INPUTS = ROOT / "input.json"
CPP = ROOT / "tap.cpp"
EXE = ROOT / "tap"
FIT = ROOT / "files.json"
UNIFORM = "stage-base"
ARMS = d.STAGE
GUIDED, FLAT, MATCHED, REVERSE = ARMS
RESET = d.STAGE_RESET
ORDER = (UNIFORM, *ARMS, RESET)
GROUPS = {
    "verdict": slice(0, 64),
    "lookup": slice(64, 112),
    "citation": slice(112, 176),
}
COUNT = 176
REPEATS = tuple(range(0, COUNT * 2, 19))
DIM = 3072


def pending():
    batches = []
    for start in (0, 8):
        requests = []
        for family, above, other in product(range(start, start + 8), (0, 1), (0, 1)):
            a, b = (data.example(family, above, s, other, pending=True) for s in (0, 1))
            if a != b:
                raise ValueError("Measurement visible before lookup")
            requests.extend(a)
        batches.append(requests)
    return batches


def prepare():
    from transformers import AutoTokenizer

    import transfer

    tok = AutoTokenizer.from_pretrained(
        t.L.LAB / t.L.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    rows = []
    for split in pending():
        group = []
        for ex in split:
            p, y = transfer.encode(tok, ex)
            group.append([p, y[0]])
        rows.append(group)
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = INPUTS.with_suffix(".pending")
    write(tmp, {"design": digest(pending()), "rows": rows, "digest": digest(rows)})
    panels(tmp)
    if INPUTS.exists() and read(INPUTS) != read(tmp):
        raise ValueError("Different tokenization")
    tmp.replace(INPUTS)
    print(
        "Validated", len(rows), "sets of preceding tool calls", digest(rows), flush=True
    )


def panels(file=INPUTS):
    doc = read(file)
    if (
        doc["design"] != digest(pending())
        or doc["digest"] != digest(doc["rows"])
        or doc["digest"]
        != "75a96792b0a4e531c295f8d876d9a0aa892091581bebe75cdea11ae5a566de61"
    ):
        raise ValueError("Changed requests")
    out = []
    decisions = data.checked()
    if digest(decisions) != v.PANEL:
        raise ValueError("Wrong verdict histories")
    seen = set()
    for group, requests in zip(decisions, doc["rows"], strict=True):
        if sorted(y for p, y in requests) != [1488] * 32 + [19267] * 16:
            raise ValueError("Missing request type")
        rows = (
            [[ids[: i + 1], y] for _, ids, i, y, _ in group]
            + requests
            + [[ids[: i + 3], ids[i + 3]] for _, ids, i, _, _ in group]
        )
        if len(rows) != COUNT:
            raise ValueError("Incomplete panel")
        for j, (p, y) in enumerate(rows):
            if (
                len(p) > 512
                or p[:2] != [1, 17]
                or tuple(p) in seen
                or (j < 112 and p[-4:] != [34, 35, 6566, 1058])
                or (
                    j >= 112
                    and (
                        p[-2] not in (data.YES, data.NO)
                        or p[-1] != 1032
                        or y not in range(1048, 1058)
                    )
                )
            ):
                raise ValueError("Unmatched prompt")
            seen.add(tuple(p))
        out.append(rows)
    return out


def marker(k):
    if k not in (*ORDER, *d.MARGIN_ORDER):
        raise ValueError("Unknown intervention")
    return ROOT / (k + ".json")


def path(k):
    marker(k)
    return (
        d.model(d.PACKED)
        if k in (UNIFORM, RESET, d.MARGIN_RESET)
        else ROOT / (k + ".gguf")
    )


def info(k):
    if k in (UNIFORM, RESET, d.MARGIN_RESET):
        return d.packed()
    if k in d.MARGIN:
        import dense_margin

        return dense_margin.records()["files"][k]
    import dense_stage_fit

    return dense_stage_fit.records()["files"][k]


def source():
    text = gpu.source()
    old = "mp.load_mode = LLAMA_LOAD_MODE_MMAP;"
    if text.count(old) != 1:
        raise ValueError("Changed native reader")
    return text.replace(old, "mp.load_mode = LLAMA_LOAD_MODE_NONE;")


def config(k):
    if CPP.read_text() != source():
        raise ValueError("Changed stage capture")
    return {
        "version": 1,
        "key": k,
        "source": checksum(CPP),
        "exe": checksum(EXE),
        "model": info(k)["model"],
        "adapter": t.trained.checked()["plain"]["sha256"],
        "runtime": t.search.c.m.runtime.checked(),
        "rows": digest(panels()),
        "repeat": list(REPEATS),
    }


def trace(k):
    return marker(k).with_suffix(".bin")


def verify_repeats(raw):
    n = gpu.f.CAPTURE.size
    if len(raw) != (2 * COUNT + len(REPEATS)) * n:
        raise ValueError("Incomplete activation capture")
    for j, i in enumerate(REPEATS, start=COUNT * 2):
        if raw[i * n : (i + 1) * n] != raw[j * n : (j + 1) * n]:
            raise ValueError("Repeated normalized state or prediction changed")


def checked(k, file=None):
    doc = read(file or marker(k))
    if doc["config"] != config(k) or doc["sha256"] != checksum(trace(k)):
        raise ValueError("Different measurements")
    raw = trace(k).read_bytes()
    verify_repeats(raw)
    if k in (RESET, d.MARGIN_RESET) and (
        raw != trace(UNIFORM).read_bytes()
        or doc["sha256"] != checked(UNIFORM)["sha256"]
    ):
        raise ValueError("Failed to restore the reference model")
    return doc


def capture(k):
    if marker(k).exists():
        checked(k)
        return
    if k == UNIFORM:
        CPP.write_text(source())
        v.m.build.build(CPP, EXE)
    cfg = config(k)
    adapter = t.trained.path("plain")

    def verify():
        if checksum(path(k)) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("File changed")

    verify()
    rows = [p for split in panels() for p, y in split]
    rows.extend([rows[i] for i in REPEATS])
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(p), *p])) + "\n" for p in rows)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.search.c.m.runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    tmp = trace(k).with_suffix(".raw")
    log = marker(k).with_suffix(".log")
    with log.open("wb") as err:
        subprocess.run(
            [EXE, path(k), adapter, tmp, "4"],
            env=env,
            text=True,
            input=payload,
            stderr=err,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete GPU run")
    verify()
    verify_repeats(tmp.read_bytes())
    tmp.replace(trace(k))
    dest = marker(k).with_suffix(".pending")
    write(dest, {"config": cfg, "sha256": checksum(trace(k))})
    checked(k, dest)
    dest.replace(marker(k))


def initial():
    from campaign import Work

    yield Work(
        "stage-inputs",
        INPUTS,
        ("./torch-run", "dense_stage.py", "prepare"),
        (data.INPUTS,),
    )
    yield Work(
        "stage-capture-" + UNIFORM,
        marker(UNIFORM),
        (*d.job().command[:-2], "dense_stage.py", UNIFORM),
        (INPUTS, bias.marker(bias.ORDER[-1])),
    )

    yield Work(
        "stage-fit-codes",
        FIT,
        ("./torch-run", "dense_stage_fit.py"),
        (marker(UNIFORM), v.CHOICE),
    )


def follow(order=d.STAGE_ORDER, fit_file=FIT, prefix="stage"):
    import dense_blind as blind
    from campaign import Work

    for before, k in pairwise((UNIFORM, *order)):
        yield Work(
            prefix + "-capture-" + k,
            marker(k),
            (*d.job().command[:-2], "dense_stage.py", k),
            (marker(before), fit_file),
        )
    for i, k in enumerate(order):
        parents = (
            marker(order[-1]),
            t.marker(d.RETURN, "tools"),
            fit_file,
            t.trained.DONE,
        )
        if i:
            parents += (t.marker(order[i - 1], "tools"),)
        yield Work(
            prefix + "-tools-" + k,
            t.marker(k, "tools"),
            (*d.job().command[:-2], "dense_trial.py", k, "tools"),
            parents,
        )
    for i, k in enumerate(order):
        parents = (
            marker(order[-1]),
            blind.marker(d.RETURN, blind.SHORT),
            t.marker(order[-1], "tools"),
            fit_file,
        )
        if i:
            parents += (blind.marker(order[i - 1], blind.SHORT),)
        yield Work(
            prefix + "-blind-" + k,
            blind.marker(k, blind.SHORT),
            (*d.job().command[:-2], "dense_blind.py", k, blind.SHORT),
            parents,
        )


def later(order=d.STAGE_ORDER, fit_file=FIT, prefix="stage"):
    from campaign import Work

    for mode in ("year", "reserve", "direct", "resident"):
        for i, k in enumerate(order):
            deps = [
                fit_file,
                t.marker(d.PACKED, mode),
                t.marker(order[-1], "tools"),
                marker(order[-1]),
            ]
            if mode == "year":
                deps.append(t.search.season.marker("teacher"))
            if mode in ("reserve", "resident"):
                deps.extend([t.L.INPUTS, t.TEACHER])
            if i:
                deps.append(t.marker(order[i - 1], mode))
            yield Work(
                prefix + "-" + mode + "-" + k,
                t.marker(k, mode),
                (*d.job().command[:-2], "dense_trial.py", k, mode),
                tuple(deps),
            )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        capture(sys.argv[1])
