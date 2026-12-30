"""Paired decision probe on CPU with exact GGUF scale edits and private activations."""

import os
import subprocess
from pathlib import Path

import layer_runtime
import rule_keep_turns as lessons
import rule_pair_distill as p
import rule_stride_cpu as runner
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = Path(".local/results/inquiry/verdict")
SOURCE = Path("rule_verdict_cpu.cpp")
EXE = ROOT / "probe"
INPUTS = ROOT / "inputs.json"
PARENT = p.ARMS[-1]
BASE = p.model(PARENT)
ADAPTER = p.path(PARENT)
YES, NO = 57445, 14089
SPLITS = ("select", "check", "reworded")
CONTEXTS = ("reading", "both", "missing", "supplied")
PIN = "5aae8120c1d38f2ce35a63cb94387d16157000c4427d8f9acd10c41163c3409f"
THREADS = 5


def prepare():
    from transformers import AutoTokenizer

    live = p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    original = lessons.material()
    encoded = lessons.encode(tok, original)
    if digest(encoded) != PIN or [tok.decode([v]).strip() for v in (YES, NO)] != [
        "YES",
        "NO",
    ]:
        raise ValueError("Changed lesson set or verdict tokens")
    data = {}
    for name, i, start, step in zip(
        SPLITS, (0, 1, 1), (0, 0, 1), (2, 4, 4), strict=True
    ):
        groups = original[i][start::step]
        for a, b in zip(groups[::2], groups[1::2], strict=True):
            for kind in CONTEXTS:
                j = lessons.KINDS.index(kind)
                x, y = a[j], b[j]
                if (
                    x["system"] != y["system"]
                    or x["user"].splitlines()[1:] != y["user"].splitlines()[1:]
                ):
                    raise ValueError("Unmatched evidence")
                if (
                    kind in CONTEXTS[:2]
                    and x["gold"].split()[1:] != y["gold"].split()[1:]
                ):
                    raise ValueError("Changed citation")
        data[name] = {
            key: [[x, y[0]] for kind, x, y in encoded[i] if kind == key][start::step]
            for key in CONTEXTS
        }
    validate(data)
    write(INPUTS, {"data": data, "digest": digest(data)})
    print("Verified prompt identities", digest(data), flush=True)


def validate(data):
    seen = set()
    if set(data) != set(SPLITS):
        raise ValueError("Missing split")
    for group in data.values():
        if set(group) != set(CONTEXTS):
            raise ValueError("Missing context")
        for key in CONTEXTS:
            rows = group[key]
            if len(rows) != 12:
                raise ValueError("Missing pair")
            for x, y in zip(rows[::2], rows[1::2], strict=True):
                expect = (
                    {YES, NO}
                    if key in CONTEXTS[:2]
                    else {19267 if key == "missing" else 1488}
                )
                if {x[1], y[1]} != expect:
                    raise ValueError("Mismatched action")
            for ids, _ in rows:
                if (
                    not 4 < len(ids) <= 512
                    or ids[-4:] != [34, 35, 6566, 1058]
                    or tuple(ids) in seen
                ):
                    raise ValueError("Invalid or repeated decision")
                seen.add(tuple(ids))


def inputs():
    doc = read(INPUTS)
    data = doc["data"]
    if doc["digest"] != digest(data):
        raise ValueError("Corrupt token file")
    validate(data)
    return [
        (split, k, ids, y)
        for split in SPLITS
        for k in CONTEXTS
        for ids, y in data[split][k]
    ]


def capture(file, label, rows):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Hide accelerators from this CPU check")
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(ids), *ids])) + "\n" for _, _, ids, _ in rows)
    )
    path = ROOT / (label + ".bin")
    tmp = path.with_suffix(".partial")
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    linked = subprocess.check_output(["ldd", str(EXE)], text=True, env=env)
    if (
        "libllama.so.1 => " + str(layer_runtime.LIB) + " " not in linked
        or "not found" in linked
    ):
        raise ValueError("Missing per-layer runtime")
    with path.with_suffix(".log").open("w") as log:
        subprocess.run(
            [str(EXE), str(file), str(ADAPTER), str(tmp), str(THREADS)],
            input=payload,
            stderr=log,
            text=True,
            check=True,
            env=env,
        )
    if tmp.stat().st_size != len(rows) * 4 * (3072 + 4):
        raise ValueError("Missing vectors")
    tmp.replace(path)
    return checksum(path)


def config():
    rows = inputs()
    if (
        read(INPUTS)["digest"]
        != "602458de80535e9e8d9e92f1afe936c55ddcd4852c6313b3afcb83daa6a1c74c"
    ):
        raise ValueError("Wrong diagnostic tasks")
    prior = p.records()["files"][PARENT]
    return {
        "parent": PARENT,
        "model": prior["model"],
        "adapter": prior["sha256"],
        "inputs": digest(rows),
        "source": checksum(SOURCE),
        "binary": checksum(EXE),
        "libraries": [
            checksum(runner.BUILD.BIN / ("lib" + name + ".so"))
            for name in ("ggml", "ggml-base", "ggml-cpu")
        ],
        "per_layer": layer_runtime.checked()["library"],
        "threads": THREADS,
    }


def parent_capture():
    from memory_watch import GIB, available

    if available() < 28 * GIB:
        raise RuntimeError("Insufficient headroom alongside the active model")
    cfg = config()
    if checksum(BASE) != cfg["model"] or checksum(ADAPTER) != cfg["adapter"]:
        raise ValueError("Wrong weights")
    print("Parent verified", flush=True)
    value = capture(BASE, "base", inputs())
    if (
        cfg != config()
        or checksum(BASE) != cfg["model"]
        or checksum(ADAPTER) != cfg["adapter"]
    ):
        raise ValueError("Changed weights")
    write(ROOT / "base.json", {"config": cfg, "fingerprint": value})


HEAD_SOURCE = Path("rule_verdict_head.cpp")
HEAD = ROOT / "readout"


def build_head():
    lib = runner.BUILD
    ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-O3",
            f"-I{lib.LIB / 'ggml/include'}",
            f"-L{lib.BIN}",
            f"-Wl,-rpath,{lib.BIN}",
            str(HEAD_SOURCE),
            "-lggml-cpu",
            "-lggml-base",
            "-o",
            str(HEAD),
        ],
        check=True,
    )


if __name__ == "__main__":
    prepare()
