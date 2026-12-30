"""Transfer low-bit code optimization to the uncut, organized local student."""

import sys
from pathlib import Path

import layer_reserve as prior
import rule_vote_bits as bits
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = Path(".local/results/inquiry/intact-codes")
SOURCE = prior.lift.MODEL
ORIGINAL = "organized"
PACKED = "uniform"
ARMS = (
    "restored-ffn",
    "matched-ffn",
    "restored-table",
    "matched-table",
    "restored-both",
)
SUBSETS = ("map-top", "map-bottom", "map-random", "map-matched")
BACK = "map-reset"
DECISIONS = ("decision-top", "decision-bottom", "decision-random", "decision-matched")
RETURN = "decision-reset"
STAGE = ("stage-guided", "stage-flat", "stage-matched", "stage-reverse")
STAGE_RESET = "stage-reset"
STAGE_ORDER = (*STAGE, STAGE_RESET)
MARGIN = (
    "margin-centered",
    "margin-protected",
    "margin-free",
    "margin-matched",
    "margin-reverse",
)
MARGIN_RESET = "margin-reset"
MARGIN_ORDER = (*MARGIN, MARGIN_RESET)
ROW_EDITS = (*STAGE_ORDER, *MARGIN_ORDER)
FLOW = ("flow-paired", "flow-local", "flow-away", "flow-matched")
FLOW_RESET = "flow-repeat"
FLOW_ORDER = (*FLOW, FLOW_RESET)
KEYS = (bits.VOCAB, *(k for i in range(26) for k in bits.inputs(i)))
DONE = ROOT / "packed.json"
WEIGHTS = "2fc63a803423e11e0682e336dcbe8303111a01a599ed9a9d4e5845568617b358"
PARAMS = 3244981248
SIZE = 1858489248
SAVED = 12 * (100 * 131072 + 34 * 8448 * 52)
FIT = ROOT / "inputs.json"


def model(k):
    if k == ORIGINAL:
        return SOURCE
    if k not in (*ARMS, *SUBSETS, *DECISIONS, *FLOW, PACKED):
        raise ValueError("Unknown weight variant")
    return ROOT / (k + ".gguf")


def source():
    path, doc = prior.t.file_info(prior.t.INTACT)
    if (
        path != SOURCE
        or (doc["sha256"], doc["parameters"], doc["bytes"]) != (WEIGHTS, PARAMS, SIZE)
        or SOURCE.stat().st_size != SIZE
    ):
        raise ValueError("Changed uncut student")
    return {"model": WEIGHTS, "bytes": SIZE, "parameters": PARAMS}


def config():
    return {
        "version": 1,
        "parent": source(),
        "keys": list(KEYS),
        "quantizer": checksum(bits.c.w.LIB),
    }


def packed(file=DONE):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or data["parameters"] != PARAMS
        or data["bytes"] != SIZE - SAVED
        or model(PACKED).stat().st_size != SIZE - SAVED
        or data["model"] == WEIGHTS
    ):
        raise ValueError("Changed deployment")
    return data


def run():
    import numpy as np

    import bit_tensors as bt
    import ffn_residual as f

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    if checksum(SOURCE) != WEIGHTS:
        raise ValueError("Changed weights")
    gg = bt.library()
    reader = gg.GGUFReader(str(SOURCE))
    if sum(int(t.n_elements) for t in reader.tensors) != PARAMS:
        raise ValueError("Wrong parameter count")
    header, offsets = bits.directory(reader, KEYS)
    tmp = model(PACKED).with_suffix(".partial")
    expected = {}
    with tmp.open("wb") as out:
        import hashlib

        out.write(header)
        for t in reader.tensors:
            key = t.name
            if key not in KEYS:
                f.write_at(out, offsets, key, t.data)
                continue
            rows = 131072 if key == bits.VOCAB else 8448
            raw = t.data.reshape(rows, -1)
            out.seek(offsets[key][0])
            h = hashlib.sha256()
            for j in range(0, rows, 768):
                x = np.ascontiguousarray(
                    gg.dequantize(raw[j : j + 768], t.tensor_type), dtype="f"
                )
                if x.shape[1] != 3072 or not np.isfinite(x).all():
                    raise ValueError("Invalid source row")
                q = f.pack(x, kind=11)
                h.update(q)
                if out.write(q) != q.nbytes:
                    raise ValueError("Short write")
            expected[key] = h.digest()
            print("Packed", key, flush=True)
    new = gg.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != SIZE - SAVED
        or bytes(new.data[: new.data_offset]) != header
        or set(expected) != set(KEYS)
    ):
        raise ValueError("Wrong file size or directory")
    for old, t in zip(reader.tensors, new.tensors, strict=True):
        if (
            t.name != old.name
            or not np.array_equal(old.shape, t.shape)
            or t.data_offset != offsets[t.name][0]
        ):
            raise ValueError("Different tensor")
        if t.name in expected:
            if (
                int(t.tensor_type) != 11
                or hashlib.sha256(t.data).digest() != expected[t.name]
            ):
                raise ValueError("Changed codes")
        elif t.tensor_type != old.tensor_type or not np.array_equal(t.data, old.data):
            raise ValueError("Changed unedited tensor")
    sha = checksum(tmp)
    if (
        checksum(SOURCE) != WEIGHTS
        or config() != cfg
        or (model(PACKED).exists() and checksum(model(PACKED)) != sha)
    ):
        raise ValueError("Conflicting files")
    tmp.replace(model(PACKED))
    data = {"model": sha, "parameters": PARAMS, "bytes": SIZE - SAVED}
    pending = DONE.with_suffix(".pending")
    write(pending, {"config": cfg, "data": data, "digest": digest(data)})
    packed(pending)
    pending.replace(DONE)
    print("Verified", SIZE - SAVED, "bytes", PARAMS, "parameters", flush=True)


def examples():
    import work_preserve as w

    lessons = w.s.lessons
    train = [x for group, _ in lessons.lessons()[:16] for x in group]
    probe = [x for f in (False, True) for pair in lessons.probe(f) for x in pair]
    cat = read(w.f.e.SNAPSHOT)
    tools = w.f.lessons()
    labels = list(dict.fromkeys(q[0]["name"] for q in tools))
    splits = []
    for rows, names in ((train, labels[:8]), (probe, labels[8:])):
        commands = [z for q in tools if q[0]["name"] in names for z in w.f.rows(q, cat)]
        splits.append((rows, commands))
    prompts = [
        p
        for rows, commands in splits
        for p in [*(x[0] for x in rows), *(x["user"] for x in commands)]
    ]
    if (
        [(len(x), len(y)) for x, y in splits] != [(128, 128), (64, 64)]
        or len(set(prompts)) != 384
        or set(prompts) & {q.prompt for q in prior.live.fresh()}
    ):
        raise ValueError("Invalid calibration split")
    return splits


def prepare():
    from transformers import AutoTokenizer

    import work_preserve as w

    live = prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    ids = []
    for rows, commands in examples():
        turns = w.s.lessons.encode(tok, rows)
        for step in (0, 1, 2):
            ids.extend(p + work[: len(work) * step // 2] for p, work, _ in turns)
        ids.extend(w.s.lessons.n.transfer.encode(tok, x)[0] for x in commands)
    ROOT.mkdir(parents=True, exist_ok=True)
    print(
        "Encoded",
        len(ids),
        min(map(len, ids)),
        max(map(len, ids)),
        len(set(map(tuple, ids))),
        digest(ids),
        flush=True,
    )
    tmp = FIT.with_suffix(".pending")
    write(tmp, {"examples": digest(examples()), "ids": ids, "digest": digest(ids)})
    if FIT.exists() and read(FIT) != read(tmp):
        raise ValueError("Changed inputs")
    tmp.replace(FIT)


PIN = "a44c6da4d9902f9ae89f7a32b16832cb002e5bf4b8b7ad42196be486639f471a"
TRACE = ROOT / "capture.bin"
TRACED = ROOT / "capture.json"
EXE = ROOT / "capture"
SRC = ROOT / "capture.cpp"


def inputs():
    doc = read(FIT)
    ids = doc["ids"]
    if (
        doc["examples"] != digest(examples())
        or digest(ids) != PIN
        or doc["digest"] != PIN
        or len(ids) != 768
        or len(set(map(tuple, ids))) != 768
        or max(map(len, ids)) > 512
    ):
        raise ValueError("Changed calibration inputs")
    return ids


def code():
    import rule_vote_trace as t

    text = t.source()
    a = text.index("    auto *adapter = ")
    b = text.index("    int count;", a)
    return text[:a] + '    check(batch, "No batch");\n' + text[b:]


def capture_config():
    if SRC.read_text() != code():
        raise ValueError("Changed capture")
    return {
        "version": 1,
        "model": source()["model"],
        "input": PIN,
        "source": checksum(SRC),
        "binary": checksum(EXE),
    }


def traced():
    import rule_vote_trace as t

    doc = read(TRACED)
    inputs()
    if (
        doc["config"] != capture_config()
        or TRACE.stat().st_size != 768 * t.STRIDE
        or checksum(TRACE) != doc["sha256"]
    ):
        raise ValueError("Invalid training states")
    return doc


def capture():
    import rule_vote_trace as t

    if TRACED.exists():
        traced()
        return
    ids = inputs()
    if checksum(SOURCE) != WEIGHTS:
        raise ValueError("Changed weights")
    SRC.write_text(code())
    t.v.runner.BUILD.build(SRC, EXE)
    cfg = capture_config()
    capture_file(SOURCE, WEIGHTS, ids, TRACE)
    if cfg != capture_config():
        raise ValueError("Changed capture")
    pending = TRACED.with_suffix(".pending")
    write(pending, {"config": cfg, "sha256": checksum(TRACE)})
    pending.replace(TRACED)
    traced()
    print("Verified 768 histories and 12 exact recaptures", flush=True)


def capture_file(path, expected, ids, dest, *, adapter=None, held=False):
    import os
    import subprocess

    import rule_vote_trace as t

    if len(ids) != 768 or digest(ids) != PIN or checksum(path) != expected:
        raise ValueError("Unexpected inputs or weights")
    if held:
        ids = ids[512:]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    rows = ids + ids[::64]
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in rows)
    )
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    with log.open("wb") as err:
        subprocess.run(
            [t.EXE if adapter else EXE, path, adapter or "none", tmp, "4"],
            env=env,
            stderr=err,
            input=payload,
            text=True,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != len(rows) * t.STRIDE
        or checksum(path) != expected
    ):
        raise ValueError("Changed deployment or offload")
    with tmp.open("r+b") as f:
        for j in range(len(ids) // 64):
            f.seek(64 * j * t.STRIDE)
            earlier = f.read(t.STRIDE)
            f.seek((len(ids) + j) * t.STRIDE)
            if earlier != f.read(t.STRIDE):
                raise ValueError("Capture did not repeat")
        f.truncate(len(ids) * t.STRIDE)
    tmp.replace(dest)


def job():
    import campaign
    import rule_vote_bits_trial as t

    return campaign.Work(
        "intact-codes-capture",
        TRACED,
        (*t.job(t.v.GUIDED).command[:-2], "dense_repack.py", "capture"),
        (FIT, DONE),
    )


if __name__ == "__main__":
    {"prepare": prepare, "pack": run, "capture": capture}[sys.argv[1]]()
