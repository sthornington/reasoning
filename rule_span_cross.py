"""Complete the three-block factorial around the two distinct two-cut exports."""

import math
import subprocess
import sys

import rule_joint_isolate as intact
import rule_span_files as files
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s = files.s
fit = s.fit
ROOT = s.ROOT / "cross"
DONE = ROOT / "files.json"
TEST = ROOT / "replayed.json"
BLOCKS = (6, 11, 24)
CELLS = {
    "repeat": [],
    "omit6": [6],
    "omit11": [11],
    "omit24": [24],
    "span2": [6, 11],
    "open2": [6, 24],
    "omit11-24": [11, 24],
    "omit6-11-24": [6, 11, 24],
}
ARMS = {k: len(v) for k, v in CELLS.items() if k not in ("repeat", "span2", "open2")}
SETS = (
    ("repeat", "omit6", "omit11", "omit24"),
    ("repeat", "open2", "span2", "omit11-24", "omit6-11-24"),
)


def job(test=False):
    import rule_joint_trial as t
    from campaign import Work

    if test:
        return Work(
            "rule-span-cross-test",
            TEST,
            (*s.j.job().command[:-1], "rule_span_cross.py", "test"),
            (DONE, files.TEST, s.replay.DONE),
        )
    return Work(
        "rule-span-cross",
        DONE,
        ("./torch-run", "rule_span_cross.py"),
        tuple(t.marker(k, "direct") for k in ("repeat", "span2", "open2")),
    )


def path(k):
    if k == "repeat":
        return intact.path(k)
    if k in ("span2", "open2"):
        return files.path(k)
    if k not in ARMS:
        raise ValueError("Unexpected deletion")
    return ROOT / (k + ".gguf")


def config():
    doc = read(files.DONE)
    if doc["digest"] != digest(doc["files"]) or any(
        doc["config"]["layouts"][k] != CELLS[k] for k in ("span2", "open2")
    ):
        raise ValueError("Different original layouts")
    return {
        "version": 1,
        "source": doc["config"]["source"],
        "prior": digest(doc),
        "layouts": CELLS,
    }


def validate(meta):
    if set(meta) != set(ARMS) or len({v["sha256"] for v in meta.values()}) != len(ARMS):
        raise ValueError("Missing or duplicated removal")
    for k, n in ARMS.items():
        if (
            meta[k]["parameters"] != fit.expected(n)
            or not 0 < meta[k]["bytes"] < fit.PARENT_BYTES
        ):
            raise ValueError("Wrong export")
    if meta["omit11"]["bytes"] != meta["omit24"]["bytes"]:
        raise ValueError("Unmatched single cuts")


def checked(arm=None):
    doc = read(DONE)
    meta = doc["files"]
    if doc["config"] != config() or doc["digest"] != digest(meta):
        raise ValueError("Changed cut")
    validate(meta)
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != meta[k]["bytes"]
            or checksum(path(k)) != meta[k]["sha256"]
        ):
            raise ValueError("Changed file")
    return meta


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    original = path("repeat")
    if checksum(original) != cfg["source"]:
        raise ValueError("Unexpected baseline")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(original))
    meta = {}
    for k, n in ARMS.items():
        info = fit.base.write_model(gg, q, fit.plan(q, CELLS[k]), {}, path(k), drop=n)
        meta[k] = {**info, "parameters": fit.expected(n)}
        print("Verified", k, meta[k]["bytes"], flush=True)
    validate(meta)
    if checksum(original) != cfg["source"] or cfg != config():
        raise ValueError("Unexpected baseline")
    write(DONE, {"config": cfg, "files": meta, "digest": digest(meta)})
    checked()


def test_config():
    cfg, groups, model = s.j.config()
    return (
        {
            "version": 1,
            "parent": digest(cfg),
            "files": digest(read(DONE)),
            "probe": checksum(s.j.EXE),
            "native": checksum(s.replay.EXE),
        },
        groups,
        model,
    )


def stats(data):
    out = {}
    if set(data["expected"]) != set(CELLS) or set(data["native"]) != set(CELLS):
        raise ValueError("Missing comparison")
    for k in CELLS:
        a = data["expected"][k]
        b = data["native"][k]["measurements"]
        matches = list(zip(a, b, strict=True))
        if len(matches) != 44 or any(
            type(token) is not int or not 0 <= token < 131072 or not 0 <= kl < math.inf
            for token, kl in a + b
        ):
            raise ValueError("Incomplete calibration")
        out[k] = (
            sum(u[0] == v[0] for u, v in matches),
            max(abs(u[1] - v[1]) for u, v in matches),
        )
    return out


def results():
    doc = read(TEST)
    if doc["config"] != test_config()[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed replay")
    return stats(doc["data"])


def test():
    cfg, groups, parent = test_config()

    def verify():
        checked()
        for k in ("open2", "span2"):
            files.checked(k)
        if checksum(parent) != config()["source"] or test_config()[0] != cfg:
            raise ValueError("Changed reference")

    def collect(evaluate, source):
        expected = {"repeat": [[token, 0.0] for group in source for token in group]}
        for k, layout in CELLS.items():
            if layout:
                expected[k] = evaluate(0, layout) + evaluate(1, layout)
        return expected

    verify()
    expected = s.j.interact(parent, groups, collect, logs=ROOT)
    native = {}
    for i, keys in enumerate(SETS):
        specs = [(len(CELLS[k]), path(k)) for k in keys]
        with (ROOT / f"native-{i}.log").open("w") as log:
            result = subprocess.run(
                [s.replay.EXE, "gpu"],
                input=s.replay.payload(groups, specs),
                text=True,
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
            )
        measured = s.replay.parse(result.stdout, 44, keys)
        if i and measured["repeat"]["measurements"] != native["repeat"]["measurements"]:
            raise ValueError("Different baselines")
        native.update(measured)
    verify()
    data = {"expected": expected, "native": native}
    stats(data)
    write(TEST, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified full factorial", results())


def edges(block):
    index = {tuple(layout): k for k, layout in CELLS.items()}
    if block not in BLOCKS:
        raise ValueError("Unexpected contrast")
    return [
        (k, index[tuple(sorted(layout + [block]))])
        for k, layout in CELLS.items()
        if block not in layout
    ]


def actions(data, panels):
    result = set()
    for part in panels:
        for rec in data[part]["rows"]:
            key = (part, rec["uid"])
            if rec["actions"][0][0] in ("web", "facts"):
                result.add(key)
    return result


def transitions(panel, observed):
    lines = []
    for block in BLOCKS:
        for a, b in edges(block):
            if a not in observed or b not in observed:
                continue
            before, after = observed[a], observed[b]
            lines.append(
                row(
                    panel,
                    block,
                    a,
                    b,
                    len(before),
                    len(after),
                    len(after - before),
                    len(before - after),
                    len(after) - len(before),
                )
            )
    return lines


def report(meta):
    if not TEST.exists():
        return []
    import rule_joint_trial as t
    import rule_joint_year as y

    verified = results()
    direct = {}
    second = {name: {} for name in y.other.season.LABELS}
    sizes = []
    meta = {**meta, **read(intact.DONE)["files"]}
    for k, layout in CELLS.items():
        record = meta[k]
        matches, difference = verified[k]
        sizes.append(
            row(
                k,
                ", ".join(map(str, layout)) or "None",
                f"{record['parameters']:,}",
                f"{record['bytes']:,}",
                matches,
                f"{difference:.3g}",
            )
        )
        marker = t.marker(k, "direct")
        if marker.exists():
            t.checked(k, "direct", meta)
            direct[k] = actions(read(marker)["data"], ("first", "second"))
        marker = y.marker(k)
        if marker.exists():
            y.checked(k, meta)
            data = read(marker)["data"]
            for name, group in second.items():
                group[k] = actions(data, (name,))
    lines = transitions("Direct", direct)
    for k, label in y.other.season.LABELS.items():
        lines += transitions(label, second[k])
    result = [
        "### Can the effect of dropping one block reverse with a different neighbor?",
        "",
        "The [three-block test](ACTIVATIONS.md#why-did-two-equally-small-files-differ-by-197-requests) checks every subset of blocks 6, 11 and 24. All other weights are unchanged. Agreement counts identical next tokens between an activation bypass and independent replay of the file. Difference measures the largest absolute change in the KL divergence from the intact student over 44 prompts.",
        "",
        "| File | Removed | Stored parameters | Bytes | Agree /44 | Difference |",
        "|---|---|---:|---:|---:|---:|",
        *sizes,
        "",
    ]
    if lines:
        result.extend(
            [
                "Each row removes the named block with the other two settings fixed. Counts include opening requests for any tool even when unnecessary or incorrect. Direct covers 240 cases and each alternate wording covers the same 144 cases. New and Lost count changes on individual prompts. This diagnostic scores the choice to request evidence. The complete search and reading scores are separate.",
                "",
                "| Panel | Block | From | To | Before | After | New | Lost | Change |",
                "|---|---:|---|---|---:|---:|---:|---:|---:|",
                *lines,
                "",
            ]
        )
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif len(sys.argv) == 1:
        export()
    else:
        raise ValueError("Unknown operation")
