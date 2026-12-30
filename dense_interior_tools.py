"""Measure tool losses after adding the teacher's interior features to the student."""

import sys
from collections import Counter
from pathlib import Path

import dense_cross_tools as old
import dense_interior_fit as f
import dense_super_tools as earlier
from binding_portable import checksum
from followups import row
from width_study import read

ROOT = f.ROOT / "tools"
DONE = ROOT / "pack.json"
PAD, RESET = earlier.PAD, earlier.RESET
ORDER = (PAD, *f.ARMS, RESET)
A, B = (f"blk.{f.LAYER}.ffn_down.weight.lora_" + side for side in ("a", "b"))
REASONS = ("first", "later", "extra", "answer", "invalid")


def merge(original, edit):
    import numpy as np

    if not {A, B} <= set(original) or edit and set(edit) != {A, B}:
        raise ValueError("Wrong layer for combination")
    pair = {key: original[key] for key in (A, B)}
    result = old.join(pair, edit, {A, B})
    for offset, r, source in [(0, 4, pair), (4, 8, edit)]:
        if not source:
            continue
        if not np.array_equal(
            result[A][offset : offset + r], source[A]
        ) or not np.array_equal(
            result[B][:, offset : offset + r] / (old.RANK // r), source[B]
        ):
            raise ValueError("Rank scaling changed the update")
    return {**original, **result}


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown controller")
    return old.path(old.RESET) if k == RESET else ROOT / (k + ".gguf")


def marker(k):
    path(k)
    return ROOT / (k + ".json")


def layout():
    return {
        "source": checksum(Path(__file__)),
        "combine": checksum(Path(old.__file__)),
        "adapter": checksum(path(RESET)),
        "fit": read(f.DONE)["digest"],
        "reference": read(old.REFERENCE)["digest"],
    }


def files(file=DONE):
    data = f.study.load(file, layout())
    if (
        set(data) != set(ORDER[:-1])
        or len({z["sha256"] for z in data.values()}) != len(data)
        or len({z["bytes"] for z in data.values()}) != 1
        or any(
            z["bytes"] != path(k).stat().st_size or z["sha256"] != checksum(path(k))
            for k, z in data.items()
        )
    ):
        raise ValueError("Changed combined adapter")
    return data


def build():
    if DONE.exists():
        files()
        return
    import bit_tensors
    from rule_vote_rank import save_adapter

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = layout()
    f.checked()
    gg = bit_tensors.library()
    source = old.holder.load(gg, path(RESET))
    records = {}
    for k in ORDER[:-1]:
        mats = merge(source, {} if k == PAD else old.holder.load(gg, f.path(k)))
        save_adapter(gg, path(k), mats, len(source))
        records[k] = {
            "params": sum(w.size for w in mats.values()),
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
        }
    f.checked()
    f.study.save(DONE, cfg, records, files)


def config(k, mode):
    cfg = old.config(old.RESET, mode)
    if k != RESET:
        cfg.update(adapter=files()[k]["sha256"])
    return dict(cfg, role="interior-tool-" + k, study=layout())


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k))
    scores = old.trial.groups(doc, config(k, mode))
    if k == RESET and old.trial.replay(doc, "direct") != old.trial.replay(
        read(old.REFERENCE), "direct"
    ):
        raise ValueError("Altered tool actions after removal")
    return scores


def run(k):
    if marker(k).exists():
        checked(k)
        return
    old.trial.evaluate(k, "tools", old.n.MODEL, marker(k), path(k), config, checked)


def jobs():
    from campaign import Work

    yield Work(
        "interior-tool-pack",
        DONE,
        ("./torch-run", "dense_interior_tools.py", "build"),
        (f.marker(f.RESET), earlier.marker(earlier.RESET)),
    )
    prev = DONE
    for k in ORDER:
        yield Work(
            "interior-tool-" + k,
            marker(k),
            (*old.n.job().command[:-1], "dense_interior_tools.py", k),
            (prev,),
        )
        prev = marker(k)


def reasons(lost, labels):
    causes = Counter(labels[k] for k in lost)
    if set(causes) - set(REASONS):
        raise ValueError("Unclassified loss")
    return [causes[k] for k in REASONS]


def report(teacher, diagnostic):
    if not marker(PAD).is_file():
        return []
    _, ref = teacher()
    parent = old.checked(old.RESET)
    padded = checked(PAD)
    info = files()[PAD]
    lines = [
        "### Which tool actions changed with the new layer 20 weights?",
        "",
        f"The [independent test](ACTIVATIONS.md#how-do-the-layer-20-changes-affect-later-tool-actions) uses a combined adapter of {info['params']:,} parameters and {info['bytes']:,} bytes for each candidate and for Pad. Original and Restore use the original adapter. Gains and losses compare each file with the padded file. Original losses count successes of the original tool adapter missing in each file. Missed counts successes of the teacher with a longer allowance. The student has 24 tokens per action. Timing excludes startup.",
        "",
        "| File | Searches /192 | Gained | Lost | Original losses | Missed | Readings /48 | Gained | Lost | Original losses | Missed | Seconds | Buffers MiB |",
        "|---|" + "---:|" * 12,
    ]
    detail = []
    for k in ("original", *ORDER):
        if k == "original":
            scores = parent
            data = read(old.marker(old.RESET))["data"]
        elif not marker(k).exists():
            break
        else:
            scores = checked(k)
            data = read(marker(k))["data"]
        stats = []
        for name in ("search", "reading"):
            got, base = scores[name], padded[name]
            stats.extend(
                (
                    len(got),
                    len(got - base),
                    len(base - got),
                    len(parent[name] - got),
                    len(ref[name] - got),
                )
            )
        elapsed = sum(data[key]["seconds"] for key in ("first", "second"))
        lines.append(
            row(k, *stats, f"{elapsed:.2f}", f"{sum(data['buffers'].values()):.2f}")
        )
        labels = diagnostic(data, scores["search"])
        lost = parent["search"] - scores["search"]
        detail.append(row(k, len(lost), *reasons(lost, labels)))
    return [
        *lines,
        "",
        "Failures below are restricted to searches the original adapter solved. Answer includes wrong citations after the correct lookups.",
        "",
        "| File | Original losses | First lookup | Later lookup | Extra request | Answer | Invalid |",
        "|---|" + "---:|" * 6,
        *detail,
        "",
    ]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[1])
