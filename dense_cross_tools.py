"""Check the real effect of a protected projection on independent tool trajectories."""

import sys
from pathlib import Path

import dense_count_fit as holder
import dense_cross_fit as fit
import dense_trial as trial
import rule_anchor_trial as prior
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

net = fit.net
n = net.n
ROOT = fit.ROOT / "tools"
DONE = ROOT / "packed.json"
PAD, RESET = "pad", "reopen"
KEYS = (PAD, *fit.ARMS)
ORIGINAL = n.widths.SMALL.PARENT
REFERENCE = prior.marker(ORIGINAL, "direct")
RANK = 16


def path(k):
    if k == RESET:
        return n.widths.files("compact")[1]
    if k not in KEYS:
        raise ValueError("Invalid stack")
    return ROOT / (k + ".gguf")


def layout():
    ref = n.widths.parent(n.widths.SMALL)
    if checksum(path(RESET)) != ref["sha256"]:
        raise ValueError("Changed tool adapter")
    return {
        "source": checksum(Path(__file__)),
        "tool": ref["sha256"],
        "fit": read(fit.DONE)["digest"],
        "rank": RANK,
        "widths": list(net.WIDTHS),
    }


def join(old, change, keys):
    import numpy as np

    if not set(old) <= keys or not set(change) <= keys:
        raise ValueError("Unsupported weights")
    result = {}
    for a in sorted(keys):
        if not a.endswith("ffn_down.weight.lora_a"):
            continue
        b = a[:-1] + "b"
        dim = net.WIDTHS[int(a.split(".")[1])]
        left = np.zeros((RANK, dim), dtype="<f2")
        right = np.zeros((net.DIM, RANK), dtype="<f2")
        for source, start, r in ((old, 0, 4), (change, 4, 8)):
            if (a in source) != (b in source):
                raise ValueError("Incomplete factors")
            if a in source:
                if source[a].shape != (r, dim) or source[b].shape != (net.DIM, r):
                    raise ValueError("Wrong factor dimensions")
                left[start : start + r] = source[a]
                right[:, start : start + r] = source[b] * (RANK // r)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Overflow")
        result[a], result[b] = left, right
    if set(result) != keys:
        raise ValueError("Unexpected tensor")
    return result


def records(file=DONE):
    doc = read(file)
    files = doc["files"]
    if (
        layout() != doc["config"]
        or digest(files) != doc["digest"]
        or set(files) != set(KEYS)
        or len({v["sha256"] for v in files.values()}) != len(KEYS)
        or len({v["bytes"] for v in files.values()}) != 1
        or any(
            checksum(path(k)) != v["sha256"] or path(k).stat().st_size != v["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed tool package")
    return files


def build():
    if DONE.exists():
        records()
        return
    import bit_tensors
    import rule_vote_rank as save

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = layout()
    fit.checked()
    gg = bit_tensors.library()
    old = holder.load(gg, path(RESET))
    keys = set(old) | set(holder.load(gg, fit.path(fit.TRANSFER)))
    files = {}
    for k in KEYS:
        mats = join(old, {} if k == PAD else holder.load(gg, fit.path(k)), keys)
        save.save_adapter(gg, path(k), mats, len(keys))
        files[k] = {
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "parameters": sum(w.size for w in mats.values()),
        }
    fit.checked()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "files": files, "digest": digest(files)})
    records(tmp)
    tmp.replace(DONE)


def marker(k):
    return ROOT / (path(k).stem + ".json")


def config(k, mode):
    ref = read(REFERENCE)
    base = ref["config"]
    if (
        mode != "tools"
        or base["model"] != n.config()["model"]
        or base["widths"] != list(net.WIDTHS)
        or base["adapter"] != checksum(path(RESET))
        or base["runtime"] != trial.search.c.m.runtime.checked()
        or digest(ref["data"]) != ref["digest"]
    ):
        raise ValueError("Changed compact controller")
    adapter = base["adapter"] if k == RESET else records()[k]["sha256"]
    return dict(
        base,
        adapter=adapter,
        role="cross-tool-" + k,
        panel="direct",
        original=digest(ref),
    )


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k))
    values = trial.groups(doc, config(k, mode))
    if k == RESET and trial.replay(doc, "direct") != trial.replay(
        read(REFERENCE), "direct"
    ):
        raise ValueError("Failed tool replay")
    return values


def run(k):
    if marker(k).exists():
        checked(k)
        return
    trial.evaluate(k, "tools", n.MODEL, marker(k), path(k), config, checked)


def jobs():
    from campaign import Work

    yield Work(
        "cross-tools-merge",
        DONE,
        ("./torch-run", "dense_cross_tools.py", "build"),
        (fit.DONE, REFERENCE),
    )
    prev = DONE
    for k in (*KEYS, RESET):
        yield Work(
            "cross-tools-" + k,
            marker(k),
            (*n.job().command[:-1], "dense_cross_tools.py", k),
            (prev,),
        )
        prev = marker(k)


def report(teacher, diagnostic):
    if not marker(PAD).is_file():
        return []
    _, long = teacher()
    baseline = checked(PAD)
    current = read(marker(PAD))["data"]
    original = read(REFERENCE)
    before = config(RESET, "tools")
    old = trial.groups({**original, "config": before}, before)
    info = records()[PAD]
    lines = [
        "### Did the interaction edit preserve independent searches?",
        "",
        f"The compact model uses its earlier task adapter on two offline catalogs. Pad adds empty columns to give every edited file the same layout of {info['parameters']:,} parameters in {info['bytes']:,} bytes. The 512 histories protected in the fit constrain activations. This check measures generated actions with 24 tokens per reply. Original uses the earlier file. Reopen requires exact restoration of its action sequences.",
        "",
        "Gained and lost compare with Pad. Missed counts wins of the deliberating 120B teacher absent from the student. First changed counts differing initial actions across the 192 search questions, even when the response ultimately succeeded. The reading control supplies the records.",
        "",
        "| File | Searches /192 | Gained | Lost | Missed | Readings /48 | Gained | Lost | Missed | First changed | Seconds | Buffers MiB |",
        "|---|" + "---:|" * 11,
    ]

    def first(data):
        return [
            v["actions"][:1]
            for key, bench in (
                ("first", trial.search.c.g.t.task),
                ("second", trial.search.c.g),
            )
            for item, v in zip(bench.panel(), data[key]["rows"], strict=True)
            if item["need"] != "read"
        ]

    source = first(current)
    if len(source) != 192:
        raise ValueError("Incorrect search panel")
    for k in ("original", *KEYS, RESET):
        if k == "original":
            data = original["data"]
            scores = old
        else:
            if not marker(k).is_file():
                break
            data = read(marker(k))["data"]
            scores = checked(k)
        diagnostic(data, scores["search"])
        values = []
        for name in ("search", "reading"):
            a, b = scores[name], baseline[name]
            values.extend([len(a), len(a - b), len(b - a), len(long[name] - a)])
        changed = sum(u != v for u, v in zip(source, first(data), strict=True))
        elapsed = sum(data[key]["seconds"] for key in ("first", "second"))
        lines.append(
            row(
                k,
                *values,
                changed,
                f"{elapsed:.2f}",
                f"{sum(data['buffers'].values()):.2f}",
            )
        )
    return lines + [""]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[1])
