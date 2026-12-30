"""Transfer the vocabulary code correction to the same 32 compressed FFN inputs."""

import math
import subprocess

import rule_vote_round as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v = r.v
ROOT = r.ROOT / "inside"
PARENT = v.GUIDED
ARMS = ("inside-directed", "inside-matched", "inside-both")
reset = "inside-origin"
DONE = ROOT / "export.json"
EXE = ROOT / "edit"
SOURCE = ROOT / "edit.cpp"
SEED = 317053
CONTROLS = {
    k: (PARENT, r.ARMS[0], v.PARENT, *(z for z in ARMS if z != k)) for k in ARMS
}


def model(k):
    if k not in ARMS:
        raise ValueError("Unknown internal adjustment")
    return ROOT / (k + ".base.gguf")


def path(k):
    model(k)
    return v.path(PARENT)


def source():
    # Keep the byte-identified vocabulary experiment intact. Specialize its
    # reader for Q4_K rows and variable widths, retaining the full update loop.
    text = r.SOURCE.read_text()
    for count, a, b in (
        (
            1,
            "dim = 3072, vocab = 131072, rank_n = 16;",
            "dim = 3072, rank_n = 16;\nstatic int vocab;\nstatic const char *key;",
        ),
        (1, '"token_embd.weight"', "key"),
        (1, "argc == 7", "argc == 9"),
        (
            1,
            "    ggml_cpu_init();",
            '    vocab=std::stoi(argv[7]); key=argv[8];\n    check(vocab>0 && vocab<=7680, "Bad row count");\n    ggml_cpu_init();',
        ),
        (2, "GGML_TYPE_Q6_K", "GGML_TYPE_Q4_K"),
        (1, "uint8_t,2520", "uint8_t,1728"),
    ):
        if text.count(a) != count:
            raise ValueError("Source changed, check code layout")
        text = text.replace(a, b)
    return text


def build():
    import rule_verdict_cpu as cpu

    lib = cpu.runner.BUILD
    SOURCE.write_text(source())
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-O3",
            f"-I{lib.LIB / 'ggml/include'}",
            f"-L{lib.BIN}",
            f"-Wl,-rpath,{lib.BIN}",
            str(SOURCE),
            "-lggml-cpu",
            "-lggml-base",
            "-o",
            str(EXE),
        ],
        check=True,
    )


def config():
    if SOURCE.read_text() != source():
        raise ValueError("Changed executable source")
    return {
        "version": 1,
        "source": checksum(SOURCE),
        "program": checksum(EXE),
        "seed": SEED,
        "round": read(r.DONE)["digest"],
        "bits": read(v.DONE)["digest"],
        "captures": v.config(),
    }


def contrasts(x):
    """Give complete, pending, measurement and wording changes equal energy."""
    import numpy as np

    if len(x) != 324:
        raise ValueError("Wrong training split")
    g = x[:216].reshape(24, 3, 3, -1)
    groups = [x[:216], x[216:], g[:, 2] - g[:, 0], g[:, :, 0, None] - g[:, :, 1:]]
    blocks = [z.reshape(-1, x.shape[1]).astype("d") for z in groups]
    if not all(0 < np.linalg.norm(z) < np.inf for z in blocks):
        raise ValueError("Missing comparison")
    return np.vstack([z / np.linalg.norm(z) for z in blocks])


def raw(k, name):
    return ROOT / (k + "-" + name + ".q3")


def load_states():
    import numpy as np

    import rule_vote_wait as w

    w.tr.checked()
    w.checked(v.s.width)
    return [
        np.memmap(file, mode="r", dtype="<f4", shape=(n, w.tr.STRIDE // 4))[
            :, : 52 * 3072
        ].reshape(n, 52, 3072)
        for file, n in [
            (w.tr.TRACE, 432),
            (w.marker(v.s.width).with_suffix(".bin"), 216),
        ]
    ]


def states(traces, tables, i):
    import numpy as np

    import rule_vote_wait as w

    pair = np.vstack(
        [np.split(x[:, 2 * i : 2 * i + 2], 2)[fold] for fold in (0, 1) for x in traces]
    )
    scale = tables[f"blk.{i}.ffn_norm.weight"].data.ravel()
    x = (w.f.normalize(pair[:, 0]) * scale).astype("f")
    return x, pair[:, 1]


def fit(traces, tables, keys):
    changed = {}
    files = [v.s.model(v.PARENT), v.model(PARENT)]
    for i in range(25):
        names = [key for key in v.inputs(i) if key in keys]
        if not names:
            continue
        x, _ = states(traces, tables, i)
        basis, fraction = r.directions(contrasts(x[:324]))
        dest = ROOT / f"{i}.bin"
        basis.tofile(dest)
        for name in names:
            t = tables[name]
            count = t.data.shape[-2]
            if t.tensor_type.name != "Q3_K" or t.n_bytes != count * 1320:
                raise ValueError("Unexpected matrix")
            patches = [raw(k, name) for k in ARMS[:2]]
            log = subprocess.check_output(
                [
                    EXE,
                    *files,
                    dest,
                    *patches,
                    str(SEED + len(changed)),
                    str(count),
                    name,
                ],
                text=True,
            )
            counts, *stats = log.splitlines()
            for file in patches:
                if file.stat().st_size != t.n_bytes:
                    raise ValueError("Truncated patch")
            changed[name] = {
                "counts": list(map(int, counts.split())),
                "energy": [list(map(float, x.split())) for x in stats],
                "fraction": fraction,
                "basis": checksum(dest),
                "patches": [checksum(f) for f in patches],
            }
            print("Refined", i, name, count, flush=True)
    return changed


def export(gg, original, info, changes, k):
    import numpy as np

    index = int(k == ARMS[1])
    parent = r.model(r.ARMS[0]) if k == ARMS[2] else v.model(PARENT)
    updated = {}
    for name in changes:
        t = original[name]
        updated[int(t.data_offset)] = np.memmap(
            raw(ARMS[index], name), mode="r", dtype="u1"
        )
    sha = v.c.w.copy_changed(parent, model(k), updated)
    tables = {t.name: t for t in gg.GGUFReader(str(model(k))).tensors}
    for name, item in changes.items():
        before, after = original[name], tables[name]
        if (
            after.data_offset != before.data_offset
            or after.tensor_type != before.tensor_type
            or not np.array_equal(after.data.ravel(), updated[int(before.data_offset)])
            or not np.array_equal(
                after.data.reshape(-1, 110)[:, 96:],
                before.data.reshape(-1, 110)[:, 96:],
            )
            or checksum(raw(ARMS[index], name)) != item["patches"][index]
        ):
            raise ValueError("Changed packing or perturbation")
    print("Reloaded", k, model(k).stat().st_size + path(k).stat().st_size, flush=True)
    return {**info, "model": sha}, tables


def measure(gg, traces, wide, arms, keys):
    import numpy as np

    adapter = gg.GGUFReader(str(v.path(PARENT)))
    if float(adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8:
        raise ValueError("Wrong scale")
    mats = {t.name: t.data.astype("f") for t in adapter.tensors}
    costs = {k: np.zeros((2, 4)) for k in arms}
    project = v.c.w.p.project
    for i in range(25):
        gate, up = v.inputs(i)
        if not keys.intersection([gate, up]):
            continue
        x, y = states(traces, wide, i)

        def feature(tables, x=x, gate=gate, up=up):
            g = project(gg, tables[gate], x)
            return g / (1 + np.exp(-np.clip(g, -80, 80))) * project(gg, tables[up], x)

        z = feature(wide)
        delta = np.vstack([feature(t) - z for t in arms.values()])
        name = f"blk.{i}.ffn_down.weight"
        diff = project(gg, wide[name], delta)
        if name + ".lora_a" in mats:
            diff += 2 * ((delta @ mats[name + ".lora_a"].T) @ mats[name + ".lora_b"].T)
        for k, h in zip(arms, np.split(diff, len(arms)), strict=True):
            costs[k] += np.array([v.costs(h[:324], y[:324]), v.costs(h[324:], y[324:])])
    return {k: x.tolist() for k, x in costs.items()}


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    previous = v.records()
    info = previous["files"][PARENT]
    keys = set(previous["plans"][PARENT]["keys"]) - {v.VOCAB}
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["matrices"]) != keys
        or set(data["files"]) != set(ARMS)
        or set(data["scores"]) != {PARENT, *ARMS[:2]}
    ):
        raise ValueError("Changed calibration or deployment")
    for name, entry in data["matrices"].items():
        rows, changes = entry["counts"]
        before, after, sham = entry["energy"]
        if not (
            0 < rows <= info["widths"][int(name.split(".")[1])]
            and rows <= changes <= 24 * rows
            and before[0] > after[0] >= 0
            and before[2] == 0
            and after[2] > 0
            and math.isclose(after[2], sham[2], rel_tol=1e-8)
        ):
            raise ValueError("Incorrect matched updates")
    for fold, label in enumerate(("fit", "check")):
        for a, b in zip(
            data["scores"][PARENT][fold], previous["plans"][PARENT][label], strict=True
        ):
            if not math.isclose(a, b, rel_tol=1e-4):
                raise ValueError("Failed previous residual replication")
    seen = {info["model"], r.records()["files"][r.ARMS[0]]["model"]}
    for k in ARMS:
        record = data["files"][k]
        if (
            record["model"] in seen
            or record != {**info, "model": record["model"]}
            or model(k).stat().st_size + path(k).stat().st_size != info["bytes"]
            or checksum(path(k)) != info["sha256"]
        ):
            raise ValueError("Changed deployment")
        seen.add(record["model"])
    return data


def run():
    import bit_tensors

    ROOT.mkdir(exist_ok=True, parents=True)
    gg = bit_tensors.library()
    build()
    cfg = config()
    traces = load_states()
    prev = v.records()
    info = prev["files"][PARENT]
    keys = set(prev["plans"][PARENT]["keys"]) - {v.VOCAB}
    files = {
        v.model(PARENT): info["model"],
        v.s.model(v.PARENT): v.s.records()["files"][v.PARENT]["model"],
        r.model(r.ARMS[0]): r.records()["files"][r.ARMS[0]]["model"],
    }

    def verify():
        if config() != cfg or any(checksum(k) != sha for k, sha in files.items()):
            raise ValueError("Changed input")

    verify()
    wide = {x.name: x for x in gg.GGUFReader(str(v.s.model(v.PARENT))).tensors}
    original = {x.name: x for x in gg.GGUFReader(str(v.model(PARENT))).tensors}
    changes = fit(traces, original, keys)
    deploy = {}
    arms = {PARENT: original}
    for k in ARMS:
        deploy[k], tables = export(gg, original, info, changes, k)
        if k != ARMS[2]:
            arms[k] = tables
    scores = measure(gg, traces, wide, arms, keys)
    print("Reconstruction", scores, flush=True)
    data = {"matrices": changes, "files": deploy, "scores": scores}
    verify()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


def report():
    from followups import row

    if not DONE.is_file():
        return []
    data = records()
    changes = sum(m["counts"][1] for m in data["matrices"].values())
    lines = [
        "### Can the same rule correct the feed-forward computation?",
        "",
        f"We changed {changes:,} existing codes in {len(data['matrices'])} matrices on the guided layout. [The correction](ACTIVATIONS.md#can-the-vocabulary-correction-transfer-to-feed-forward-layers) uses the first twelve station pairs. Matched moves the same distance in nearby coordinates. Both combines the directed internal changes with the earlier vocabulary adjustment. The three files each occupy {data['files'][ARMS[0]]['bytes']:,} bytes including the adapter.",
        "",
        "The rows measure the same normalized squared errors as the precision allocation study after projecting both changed inputs through the feed-forward layer. Each layer gets its original input vector. The score for Both on these fixed inputs is identical to that for the internal edit alone. Complete generation lets changes propagate across layers.",
        "",
        "| File | Split | Answered | Pending | Measurement | Wording | Sum |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for k in (PARENT, *ARMS[:2]):
        for split, values in zip(("Fit", "Held"), data["scores"][k], strict=True):
            lines.append(row(k, split, *(f"{a:.6f}" for a in (*values, sum(values)))))
    return [*lines, ""]


if __name__ == "__main__":
    run()
