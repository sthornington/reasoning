"""Commit a layer selection before replication and deploy independent GGUFs."""

import os
import subprocess
import sys

import dense_map as m
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, d = m.t, m.d
ORDER = (*d.SUBSETS, d.BACK)
SELECTIONS = ("top", "bottom", "random", "top")
DONE = m.ROOT / "files.json"
REPLAY = m.ROOT / "physical.json"
READER = m.ROOT / "physical"
SOURCE = READER.with_suffix(".cpp")


def plans(chosen, keys=d.SUBSETS):
    if any(
        len(chosen[s]) != 8
        or len(set(chosen[s])) != 8
        or not set(chosen[s]) <= set(range(26))
        for s in set(SELECTIONS)
    ):
        raise ValueError("Invalid intervention size")
    if set(chosen["top"]) & set(chosen["bottom"]):
        raise ValueError("Top overlaps bottom")
    return {
        k: {key: int(k == keys[3]) for i in chosen[s] for key in d.bits.inputs(i)}
        for k, s in zip(keys, SELECTIONS, strict=True)
    }


def config():
    choice = read(m.CHOICE)
    fit = read(m.marker("fit"))
    if (
        choice["fit"] != digest(fit["values"])
        or choice["fit"] != fit["digest"]
        or fit["config"]["panel"] != m.PANEL
    ):
        raise ValueError("Changed intervention scores")
    return {
        "version": 1,
        "choice": digest(choice),
        "edits": read(t.edits.DONE)["digest"],
        "plan": plans(choice["selection"]),
    }


def records(file=DONE):
    return deployment(file, config())


def deployment(file, expected):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != expected
        or doc["digest"] != digest(data)
        or set(data["files"]) != set(expected["plan"])
    ):
        raise ValueError("Changed selected deployment")
    base = read(d.DONE)["data"]
    known = {
        base["model"],
        *(v["model"] for v in read(t.edits.DONE)["data"]["files"].values()),
    }
    for k, info in data["files"].items():
        if (
            info != dict(base, model=info["model"])
            or info["model"] in known
            or d.model(k).stat().st_size != base["bytes"]
        ):
            raise ValueError("Wrong physical comparison")
        known.add(info["model"])
    return data


def export():
    if DONE.is_file():
        records()
        return
    choice = m.chosen()
    save_files(DONE, config, plans(choice))


def save_files(dest, config, plan):
    import bit_tensors

    gg = bit_tensors.library()
    cfg = config()
    study = t.edits.records()
    if plan != cfg["plan"] or checksum(d.model(d.PACKED)) != d.packed()["model"]:
        raise ValueError("Different recorded selection")
    original = {z.name: z for z in gg.GGUFReader(str(d.model(d.PACKED))).tensors}
    files = {
        k: t.edits.deploy(gg, k, original, study["matrices"], subset=cfg["plan"][k])
        for k in plan
    }
    if config() != cfg or checksum(d.model(d.PACKED)) != d.packed()["model"]:
        raise ValueError("Source changed")
    data = {"files": files}
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    deployment(tmp, cfg)
    tmp.replace(dest)


def reader_source():
    """Skip loading alternatives altogether when reading from standalone files."""
    code = m.CPP.read_text()
    a = code.index("    std::array<Matrix,2*layers> tensors;")
    b = code.index("    int mask=0,active=0;", a)
    c = code.index("        llama_synchronize(ctx);", b)
    z = code.index("        for (const auto &x:items)", c)
    code = (
        code[:a]
        + code[b:c]
        + '        check(next==0,"Physical replay only"); std::cout<<mask;\n'
        + code[z:]
    )
    return code.replace(
        "    for (const auto &t:tensors) t.verify(false,buf);", ""
    ).replace("    Buffer buf(bytes);", "")


def replay_config():
    if SOURCE.read_text() != reader_source():
        raise ValueError("Changed physical readout")
    return {
        "source": checksum(SOURCE),
        "program": checksum(READER),
        "deployment": read(DONE)["digest"],
        "scan": read(m.marker("check"))["digest"],
        "adapter": t.trained.checked()["plain"]["sha256"],
        "runtime": t.search.c.m.runtime.checked(),
    }


def validate(file=REPLAY):
    cfg = replay_config()
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != {d.PACKED, d.ARMS[0], *d.SUBSETS}
    ):
        raise ValueError("Incomplete physical check")
    raw = read(m.marker("check"))["values"]
    if digest(raw) != cfg["scan"]:
        raise ValueError("Changed check split")
    for k, i in zip(
        (d.PACKED, d.ARMS[0], *d.SUBSETS[:3]), (0, 27, 54, 55, 56), strict=True
    ):
        if raw[i][1] != data[k]:
            raise ValueError(f"Changed physical scores in {k}")
    return data


def physical():
    m.checked("check")
    files = {
        **records()["files"],
        d.PACKED: d.packed(),
        d.ARMS[0]: t.edits.records()["files"][d.ARMS[0]],
    }
    SOURCE.write_text(reader_source())
    m.build.build(SOURCE, READER)
    cfg = replay_config()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.search.c.m.runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    rows = m.panel()[1]
    result = {}
    for k, info in files.items():
        path = d.model(k)
        if checksum(path) != info["model"]:
            raise ValueError("Changed GGUF")
        log = m.ROOT / (k + ".log")
        with log.open("wb") as err:
            text = subprocess.check_output(
                [READER, path, t.trained.path("plain"), "unused"],
                input=m.payload(rows, [0, 0]),
                env=env,
                stderr=err,
                text=True,
            )
        first, again = map(m.decode, text.splitlines())
        if (
            first != again
            or first[0] != 0
            or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
            or checksum(path) != info["model"]
        ):
            raise ValueError("Invalid physical repeat")
        result[k] = first[1]
        print("Read", k, flush=True)
    tmp = REPLAY.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": result, "digest": digest(result)})
    validate(tmp)
    tmp.replace(REPLAY)


def job(k, mode):
    from campaign import Work

    if k not in ORDER or mode not in t.MODES:
        raise ValueError("Unregistered variant")
    deps = [
        DONE,
        m.marker("check"),
        t.marker(d.PACKED, mode),
        t.marker(d.ARMS[0], mode),
    ]
    if k != ORDER[0]:
        deps.append(t.marker(ORDER[ORDER.index(k) - 1], mode))
    if mode in ("tools", "year"):
        deps.append(t.trained.DONE)
    if mode == "year":
        deps.extend([t.search.season.marker("teacher"), t.marker(k, "tools")])
    if mode not in ("tools", "direct", "year"):
        deps.extend([t.TEACHER, t.L.INPUTS, t.marker(k, "tools")])
    return Work(
        "intact-selected-" + mode + "-" + k,
        t.marker(k, mode),
        (*d.job().command[:-2], "dense_trial.py", k, mode),
        tuple(deps),
    )


def early():
    from campaign import Work

    yield Work(
        "intact-selected-export",
        DONE,
        ("./torch-run", "dense_select.py", "export"),
        (m.CHOICE, t.marker(t.LAST, "tools")),
    )
    yield Work(
        "intact-selected-replay",
        REPLAY,
        (*d.job().command[:-2], "dense_select.py", "physical"),
        (DONE, m.marker("check")),
    )
    for k in ORDER:
        yield job(k, "tools")


def later():
    for mode in ("year", "reserve", "direct", "resident", "ordinary"):
        for k in ORDER:
            yield job(k, mode)


if __name__ == "__main__":
    {"export": export, "physical": physical}[sys.argv[1]]()
