"""Matched incomplete histories for the two-channel evidence intervention."""

import os
import subprocess
import sys

import rule_vote_factors as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = f.d
tr, v = d.tr, d.v
ROOT = f.ROOT / "wait"
IDS = ROOT / "prefixes.json"
PIN = "3f93a1b4c77b0f636c18fb413afdedc7e384c8780b23b8aed80c2e81c67031e9"
N = 108


def prompts():
    items = []
    examples = list(tr.cross.prompts())
    tr.cross.validate(examples)
    for index, _, delta, _, example in examples:
        if delta != 0:
            continue
        before, archive = example["user"].split("Action WEB ")
        if not archive.endswith(f"Lookups remaining: {index % 2}. Next action?"):
            raise ValueError("Different tool budget")
        if index % 2 == 0:
            initial, _ = before.split("Action FACT ")
            items.append(
                (
                    index,
                    "FACT",
                    example["system"],
                    initial + "Lookups remaining: 2. Next action?",
                )
            )
        items.append(
            (
                index,
                "WEB",
                example["system"],
                before + f"Lookups remaining: {1 + index % 2}. Next action?",
            )
        )
    if len(items) != 2 * N or len({r[3] for r in items}) != 2 * N:
        raise ValueError("Incomplete prompts")
    return items


def prepare():
    from transformers import AutoTokenizer

    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = prompts()
    rows = []
    for _, action, system, user in data:
        x, y = v.lessons.m.nt.transfer.encode(
            tok, {"system": system, "user": user, "gold": action}
        )
        if y != {"FACT": [19267, 4061, 2], "WEB": [1488, 34112, 2]}[action]:
            raise ValueError("Wrong action token")
        rows.append([x, y[0]])
    print(
        "Prefix IDs",
        digest(rows),
        {action: y for (_, action, _, _), (_, y) in zip(data, rows, strict=True)},
        flush=True,
    )
    if digest(rows) != PIN:
        raise ValueError("Changed tokenizer")
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = IDS.with_suffix(".pending")
    write(tmp, {"source": digest(data), "rows": rows})
    inputs(tmp)
    tmp.replace(IDS)


def inputs(path=None):
    doc = read(path or IDS)
    data = prompts()
    rows = doc["rows"]
    if doc["source"] != digest(data) or digest(rows) != PIN:
        raise ValueError("Changed prompts")
    seen = {tuple(x) for _, _, x, _ in tr.cross.inputs()}
    for i, ((x, y), (index, action, _, _)) in enumerate(zip(rows, data, strict=True)):
        if (
            (index < 12) != (i < N)
            or tuple(x) in seen
            or len(x) > 512
            or x[-4:] != [34, 35, 6566, 1058]
            or y != {"FACT": 19267, "WEB": 1488}[action]
        ):
            raise ValueError("Invalid tool prefix")
        seen.add(tuple(x))
    return rows


def marker(width):
    d.files(width)
    return ROOT / (width + ".json")


def cfg(width):
    r = d.setup(width)
    return {
        k: r[k]
        for k in ("width", "training", "source", "trace", "control", "model", "adapter")
    } | {
        "inputs": digest(inputs()),
        "cuda": checksum(v.runner.BUILD.BIN / "libggml-cuda.so"),
    }


def verify(width):
    ref = marker(width).with_suffix(".control")
    trace = marker(width).with_suffix(".bin")
    if (
        ref.stat().st_size != 2 * N * d.f.CAPTURE.size
        or trace.stat().st_size != 2 * N * tr.STRIDE
    ):
        raise ValueError("Incomplete capture")
    with ref.open("rb") as a, trace.open("rb") as b:
        for i in range(2 * N):
            raw = a.read(d.f.CAPTURE.size)
            b.seek((i + 1) * tr.STRIDE - d.f.CAPTURE.size)
            if b.read(d.f.CAPTURE.size) != raw:
                raise ValueError("Tap changed output")
            d.f.winner(d.f.CAPTURE.unpack(raw)[-4:])
    return [checksum(ref), checksum(trace)]


def checked(width, file=None):
    doc = read(file or marker(width))
    if doc["config"] != cfg(width) or doc["hashes"] != verify(width):
        raise ValueError("Incomplete measurement")
    return doc


def capture(width):
    model, adapter = d.files(width)
    config = cfg(width)

    def verify_source():
        if (
            checksum(model) != config["model"]
            or checksum(adapter) != config["adapter"]
            or config != cfg(width)
        ):
            raise ValueError("Changed parent")

    verify_source()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    rows = inputs()
    lines = [str(len(rows)), *(" ".join(map(str, [len(x), *x])) for x, _ in rows)]
    for binary, suffix in ((tr.gpu.EXE, ".control"), (tr.EXE, ".bin")):
        path = marker(width).with_suffix(suffix)
        log = path.with_suffix(suffix + ".log")
        with log.open("wb") as out:
            subprocess.run(
                [str(binary), str(model), str(adapter), str(path), str(v.THREADS)],
                input="\n".join(lines) + "\n",
                text=True,
                env=env,
                stderr=out,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
            raise ValueError("Incomplete offload")
    verify_source()
    tmp = marker(width).with_suffix(".pending")
    write(tmp, {"config": config, "hashes": verify(width)})
    checked(width, tmp)
    tmp.replace(marker(width))
    print("Replayed", width, len(rows), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "vote-wait-inputs",
        IDS,
        ("./torch-run", "rule_vote_wait.py", "prepare"),
        (f.DONE,),
    )
    for width in d.WIDTHS:
        yield Work(
            "vote-wait-" + width,
            marker(width),
            (*d.pos.job().command[:-1], "rule_vote_wait.py", width),
            (IDS, d.marker(width)),
        )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        capture(sys.argv[1])
