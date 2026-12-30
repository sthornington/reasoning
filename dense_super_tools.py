"""Keep the rank-four search weights, adding slots only at the final layer."""

import sys
from pathlib import Path

import dense_cross_tools as original
import dense_super_fit as f
from binding_portable import checksum
from followups import row
from width_study import read

p, t = f.p, original.trial
ROOT = f.ROOT / "tools"
DONE = ROOT / "adapter.json"
PAD, RESET = "pad", "restore"
ORDER = (PAD, *f.ARMS, RESET)
A = "blk.25.ffn_down.weight.lora_a"
B = "blk.25.ffn_down.weight.lora_b"


def merge(old, additional):
    import numpy as np

    if (
        not {A, B} <= set(old)
        or old[A].shape != (4, p.D)
        or old[B].shape != (p.D, 4)
        or additional
        and (
            set(additional) != {A, B}
            or additional[A].shape != (1, p.D)
            or additional[B].shape != (p.D, 1)
        )
    ):
        raise ValueError("Unexpected final-layer layout")
    x = np.zeros((8, p.D), dtype="<f2")
    y = np.zeros((p.D, 8), dtype="<f2")
    x[:4], y[:, :4] = old[A], old[B] * 2
    if additional:
        x[4:5], y[:, 4:5] = additional[A], additional[B] * 8
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Merged factors overflowed")
    if (
        not np.array_equal(y[:, :4] / 2, old[B])
        or additional
        and not np.array_equal(y[:, 4:5] / 8, additional[B])
    ):
        raise ValueError("Scaling changed during merge")
    return {**old, A: x, B: y}


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown arm")
    return original.path(original.RESET) if k == RESET else ROOT / (k + ".gguf")


def marker(k):
    path(k)
    return ROOT / (k + ".json")


def layout():
    return {
        "source": checksum(Path(__file__)),
        "teacher_fit": read(f.DONE)["digest"],
        "source_tool": checksum(path(RESET)),
        "previous": read(original.REFERENCE)["digest"],
    }


def files(file=DONE):
    data = p.m.load(file, layout())
    if (
        set(data) != set(ORDER[:-1])
        or len({z["sha256"] for z in data.values()}) != len(data)
        or len({v["bytes"] for v in data.values()}) != 1
        or any(
            v["bytes"] != path(k).stat().st_size or v["sha256"] != checksum(path(k))
            for k, v in data.items()
        )
    ):
        raise ValueError("Invalid tool files")
    return data


def build():
    if DONE.exists():
        files()
        return
    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = layout()
    original.checked(original.RESET)
    gg = bit_tensors.library()
    f.checked()
    old = load(gg, path(RESET))
    table = {}
    for k in ORDER[:-1]:
        merged = merge(old, {} if k == PAD else load(gg, f.path(k)))
        save_adapter(gg, path(k), merged, len(merged))
        table[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "params": sum(x.size for x in merged.values()),
        }
    f.checked()
    p.m.save(DONE, cfg, table, files)


def config(k, mode):
    base = original.config(original.RESET, mode)
    if k != RESET:
        base.update(adapter=files()[k]["sha256"])
    return dict(base, role="super-tool-" + k, study=layout())


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k))
    scores = t.groups(doc, config(k, mode))
    if k == RESET and t.replay(doc, "direct") != t.replay(
        read(original.REFERENCE), "direct"
    ):
        raise ValueError("Failed to restore reference actions")
    return scores


def run(k):
    if marker(k).exists():
        checked(k)
        return
    t.evaluate(k, "tools", p.net.n.MODEL, marker(k), path(k), config, checked)


def jobs():
    from campaign import Work

    yield Work(
        "super-tool-pack",
        DONE,
        ("./torch-run", "dense_super_tools.py", "build"),
        (f.marker(p.t.RESET), original.marker(original.RESET)),
    )
    prev = DONE
    for k in ORDER:
        yield Work(
            "super-tool-" + k,
            marker(k),
            (*p.net.n.job().command[:-1], "dense_super_tools.py", k),
            (prev,),
        )
        prev = marker(k)


def actions(data):
    out = [
        v["actions"][:1]
        for key, bench in (("first", t.search.c.g.t.task), ("second", t.search.c.g))
        for item, v in zip(bench.panel(), data[key]["rows"], strict=True)
        if item["need"] != "read"
    ]
    if len(out) != 192:
        raise ValueError("Missing first actions")
    return out


def report(teacher, diagnostic):
    if not marker(PAD).exists():
        return []
    prior = checked(PAD)
    starts = actions(read(marker(PAD))["data"])
    _, ref = teacher()
    info = files()[PAD]
    lines = [
        "### Which searches survived the 120B transfer?",
        "",
        f"The [tool comparison](ACTIVATIONS.md#does-the-teachers-joint-response-preserve-the-students-searches) gives the student 24 tokens per action on two offline catalogs. The deliberating teacher has more time. The matched adapters add {info['params']:,} parameters in {info['bytes']:,} bytes to the base. Pad uses empty columns at the last layer. Each nonempty edit occupies one column there. Restore returns to the original adapter and must replay the earlier actions exactly.",
        "",
        "Each gain and loss compares with Pad. Missed counts deliberating teacher successes that the student lost. Changed counts different first requests on the searches. The reading test supplies the evidence. Times exclude startup.",
        "",
        "| File | Searches /192 | Gained | Lost | Missed | Readings /48 | Gained | Lost | Missed | Changed | Seconds | Buffers MiB |",
        "|---|" + "---:|" * 11,
    ]
    for k in ("original", *ORDER):
        if k == "original":
            scores = original.checked(original.RESET)
            data = read(original.marker(original.RESET))["data"]
        elif not marker(k).is_file():
            break
        else:
            scores = checked(k)
            data = read(marker(k))["data"]
        diagnostic(data, scores["search"])
        stats = []
        for key in ("search", "reading"):
            u, v = scores[key], prior[key]
            stats.extend([len(u), len(u - v), len(v - u), len(ref[key] - u)])
        diff = sum(a != b for a, b in zip(starts, actions(data), strict=True))
        elapsed = sum(data[k]["seconds"] for k in ("first", "second"))
        lines.append(
            row(
                k,
                *stats,
                diff,
                f"{elapsed:.2f}",
                f"{sum(data['buffers'].values()):.2f}",
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[1])
