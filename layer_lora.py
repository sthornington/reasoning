"""Reuse self-distilled down-projection factors only at four selected layers."""

import argparse

import layer_allocation as a
import register_trial as registers
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m, r, b, t = a.m, a.r, a.b, registers.t
ROOT = a.ROOT / "adapters"
DONE = ROOT / "verified.json"
ARMS = {
    "cut": "Unadapted",
    "full": "All layers",
    "high": "High",
    "low": "Low",
    "random": "Random",
}
MODE = t.MODE


def layers():
    plans = m.checked()["plans"]
    return {k: plans[arm] for k, arm in a.PLACEMENTS.items()}


def path(k):
    if k == "full":
        return r.path("aligned")
    if k not in a.PLACEMENTS:
        raise ValueError("Unknown subset")
    return ROOT / (k + ".gguf")


def build():
    import numpy as np
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    g = r.base.tensors.library()
    source = r.checked()["aligned"]["sha256"]
    parent = g.GGUFReader(str(path("full")))
    weight = {x.name: x.data for x in parent.tensors}
    if (
        len(weight) != b.f.N * 2
        or float(parent.fields[g.Keys.Adapter.LORA_ALPHA].contents()) != r.d.ALPHA
    ):
        raise ValueError("Unrecognized adapter")
    meta = {}
    for k, ids in layers().items():
        pairs = [
            tuple(
                torch.from_numpy(weight[b.f.o.names(i)[2] + suffix].copy())
                for suffix in (".lora_a", ".lora_b")
            )
            for i in ids
        ]
        if any(
            tuple(x.shape) != (r.d.RANK, b.WIDTH)
            or tuple(y.shape) != (b.f.HIDDEN, r.d.RANK)
            for x, y in pairs
        ):
            raise ValueError("Invalid dimensions")
        r.d.export(g, path(k), pairs, layers=ids)
        book = g.GGUFReader(str(path(k)))
        if (
            len(book.tensors) != len(ids) * 2
            or float(book.fields[g.Keys.Adapter.LORA_ALPHA].contents()) != r.d.ALPHA
            or not all(np.array_equal(x.data, weight[x.name]) for x in book.tensors)
        ):
            raise ValueError("Altered coefficients")
        meta[k] = {
            "layers": ids,
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
        }
        print(k, len(ids), meta[k]["bytes"], flush=True)
    if checksum(path("full")) != source:
        raise ValueError("Changed parent")
    write(DONE, {"parent": source, "edits": meta})


def checked():
    doc = read(DONE)
    info = r.checked()["aligned"]
    edits = doc["edits"]
    if doc["parent"] != info["sha256"] or set(edits) != set(a.PLACEMENTS):
        raise ValueError("Invalid adapter family")
    for k, ids in layers().items():
        if edits[k] != {
            "layers": ids,
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
        }:
            raise ValueError("Invalid subset")
    return {**edits, "full": info, "cut": {"bytes": 0, "sha256": None}}


def marker(k, mode=MODE):
    if k not in ARMS or mode != MODE:
        raise ValueError("Unknown arm")
    return ROOT / k / "direct.json"


def config(k, mode=MODE):
    return {
        "version": 1,
        "adapter": checked()[k]["sha256"],
        "model": b.checked(r.SOURCE)["sha256"],
        "mode": mode,
        "limit": t.quick.BUDGET,
        "questions": digest(
            (t.t.SYSTEM, t.t.panel(), t.v.SYSTEM, t.v.panel(), registers.panels())
        ),
        "catalog": t.tools.design(read(t.tools.x.h.SNAPSHOT)),
    }


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Unknown policy")
    return {
        "registers": (await registers.evaluate(engine, mode))["answers"],
        "measure": await t.t.evaluate(engine, mode),
        "rooms": await t.v.evaluate(engine, mode),
        "tools": await t.tools.evaluate(engine, mode),
    }


def score(data):
    return {
        "registers": registers.score(data["registers"]),
        "measure": t.t.score(data["measure"], MODE),
        "rooms": t.t.score(data["rooms"], MODE, questions=t.v.panel()),
        "tools": t.tools.score(data["tools"], MODE, read(t.tools.x.h.SNAPSHOT)),
    }


def results(k):
    doc = read(marker(k))
    data = doc["data"]
    if doc["digest"] != digest(data) or doc["config"] != config(k):
        raise ValueError("Changed measurements")
    if (
        set(data["buffers"])
        != {"model", "KV", "compute"} | ({"adapter"} if k != "cut" else set())
        or not 0 < data["seconds"] < 1e5
    ):
        raise ValueError("Deployment cost changed")
    return score(data), data


def run(k):
    cfg = config(k)
    if k == "cut":
        rows, cost = t.e.run_student(
            r.SOURCE, MODE, marker(k).parent, evaluate_panel=evaluate
        )
    else:
        rows, cost = t.t.adapter(
            k,
            MODE,
            config=config,
            path=marker,
            evaluator=evaluate,
            files=(b.path(r.SOURCE), path(k)),
        )
    data = {**rows, **cost}
    expected = score(data)
    if cfg != config(k):
        raise ValueError("Changed deployment")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if results(k)[0] != expected:
        raise ValueError("Different replay")
    print(k, [v["absent"] for v in expected["registers"].values()], flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "layer-lora-export",
        DONE,
        ("./run-block-cut", "--layer-lora", "build"),
        (m.DONE, r.DONE),
    )
    for k in ARMS:
        yield Work(
            "layer-lora-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "layer_lora.py",
                k,
            ),
            (DONE, t.marker(t.BASE), registers.marker(t.BASE)),
        )


def report():
    from followups import row

    if not marker("cut").exists():
        return []
    summaries = []
    costs = []
    records = checked()
    control = results("cut")[0]
    for k, label in ARMS.items():
        if not marker(k).exists():
            continue
        sc, data = results(k)
        regs = sc["registers"]
        full = sum(s["known"] for s in regs.values())
        missed = [len(control[x]["wins"] - sc[x]["wins"]) for x in ("measure", "rooms")]
        summaries.append(
            row(
                label,
                full,
                *(regs[split]["absent"] for split in registers.SPLITS),
                sc["measure"]["known"],
                sc["measure"]["missing"],
                sc["rooms"]["known"],
                sc["rooms"]["missing"],
                *missed,
                len(sc["tools"]["tools"]),
                sc["tools"]["read"],
            )
        )
        count = 0 if k == "cut" else b.f.N if k == "full" else m.N
        costs.append(
            row(
                label,
                count,
                f"{count * r.d.RANK * (b.WIDTH + b.f.HIDDEN):,}",
                f"{records[k]['bytes']:,}",
                f"{sum(data['buffers'].values()):,.2f}",
                f"{data['seconds']:.2f}",
            )
        )
    return [
        "## Can four layers of LoRA recover the same decisions?",
        "",
        "We [extracted four layers](ACTIVATIONS.md#can-a-four-layer-lora-substitute-for-a-full-restoration) from the existing rank-eight residual adapter without changing the factors. We used the original 2.69B cut for every deployment, with 24 tokens per reply. Supported counts correct answers across the three registers when evidence is present. The next three columns count missing entries correctly identified. Lost counts individual measurement or room successes lost relative to the repeated cut control, including missing evidence. Tools and reading use the changed catalog.",
        "",
        "| Edit | Supported /192 | Parcels /24 | Assignments /24 | Trains /48 | Measured /128 | Absent /32 | Rooms /128 | Absent /32 | Measured lost | Rooms lost | Tools /72 | Reading /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *summaries,
        "",
        "Adapter sizes are additional to the cut. GPU buffers include the entire model and cache. Times cover generation calls in a single pass with variable response lengths.",
        "",
        "| Edit | Layers | Extra parameters | Extra bytes | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("build", *ARMS))
    k = parser.parse_args().key
    if k == "build":
        if not DONE.exists():
            build()
        checked()
    else:
        run(k)
