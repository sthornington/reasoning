"""Check task-mean shifts without using any test examples for centering."""

import digit_geometry as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f = g.f
DONE = f.ROOT / "centering.json"
KINDS = ("donor", "all", "output")
MODES = ("same", "cross", "center", "reverse")


def config():
    cfg = read(f.DONE)["config"]["model"]
    return {
        "version": 1,
        "geometry": digest(g.checked()),
        "model": cfg["origin"]["narrow"],
        "adapter": cfg["parent"],
        "calibration": g.config(),
        "arithmetic": "cpu-float32",
    }


def shift(x, target):
    # For a test block d, train on d xor 3 (changed task, changed depth).
    # Estimate the mean of the target task from d xor 2 (changed depth).
    if target not in range(4) or len(x) != 400:
        raise ValueError("Incomplete calibration")
    v = x.view(4, 100, -1)
    return v[target ^ 3].mean(0) - v[target ^ 2].mean(0)


def evaluate(x, labels):
    if len(x) != 400 or len(labels) != 400:
        raise ValueError("Incomplete fold")
    rows = []
    for target in range(4):

        def block(k):
            return slice(k * 100, (k + 1) * 100)

        target_rows = block(target)
        diff = shift(x, target)
        row = {}
        for mode in MODES:
            train = block(target ^ (2 if mode == "same" else 3))
            offset = {"center": 1, "reverse": -1}.get(mode, 0)
            rows_test = x[target_rows] + offset * diff
            row[mode] = g.counts(
                x[train], labels[train], rows_test, labels[target_rows]
            )
        rows.append(row)
    return rows


def validate(data):
    ref = g.checked()
    if set(data) != set(ref):
        raise ValueError("Wrong sites")
    for k, rec in data.items():
        if set(rec) != set(KINDS):
            raise ValueError("Missing representation")
        for kind, rows in rec.items():
            for row, orig in zip(rows, ref[k], strict=True):
                if set(row) != set(MODES):
                    raise ValueError("Missing control")
                for mode, (n, p) in row.items():
                    if not 0 <= n <= 100 or not max(0, n - 50) <= p <= n // 2:
                        raise ValueError("Invalid scores")
                    if (
                        kind != "output"
                        and mode in ("same", "cross")
                        and [n, p] != orig[mode][kind]
                    ):
                        raise ValueError(
                            "Unchanged features gave different predictions"
                        )


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed centering run")
    validate(doc["data"])
    return doc["data"]


def run():
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    cfg = config()
    base = f.b.fold.base
    lib = base.tensors.library()
    book = base.decode(lib, f.b.path(f.b.BASE), cfg["model"])
    adapter = f.b.load_adapter(
        lib, f.r.n.path(f.r.PARENT), cfg["adapter"], f.b.fold.WIDTH, "cpu"
    )
    stored = load_file(str(f.TRAIN), device="cpu")
    labels = torch.tensor([y for _, y in f.labels(f.cases()[:400])])
    data = {}
    for i in f.SITES:
        key = f.s.n.b.f.o.names(i)[2]
        w = base.tensors.decode(book[key], "cpu").float()
        x = stored[f"states.{i}"][:, 2].float().contiguous()
        output = F.linear(x, w) + f.s.d.adapter(x, *adapter[i])
        fields = {"donor": stored[f"donor.{i}"].float(), "all": x, "output": output}
        data[str(i)] = {k: evaluate(v, labels) for k, v in fields.items()}
        print("Layer", i, flush=True)
    if (
        cfg != config()
        or checksum(f.b.path(f.b.BASE)) != cfg["model"]
        or checksum(f.r.n.path(f.r.PARENT)) != cfg["adapter"]
    ):
        raise ValueError("Parent changed")
    validate(data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


def job():
    from campaign import Work

    return Work(
        "digit-task-center", DONE, ("./torch-run", "digit_center.py"), (g.DONE,)
    )


def report():
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "## Does shifting the task average recover cross-task predictions?",
        "",
        "This [follow-up](ACTIVATIONS.md#could-a-change-of-template-hide-a-shared-answer-signal) uses the same calibration examples as the channel ranking. The small output is reconstructed on CPU from saved inputs and the original quantized down projection and adapter with float32 arithmetic. The wider output was recorded on the GPU. These are predictions by a separate classifier.",
        "",
        "Same changes depth only. Cross changes both depth and operation. Center shifts the target task toward the training task using their feature means measured at the training depth. Reverse changes the sign. Each entry shows correct digits out of 400 and pairs out of 200. The averages use no test examples.",
        "",
        "| Layer | Features | Same | Cross | Center | Reverse |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for k, rec in data.items():
        for key, name in (
            ("donor", "Wider output"),
            ("all", "Small input"),
            ("output", "Small output"),
        ):
            counts = [
                " / ".join(str(sum(r[m][j] for r in rec[key])) for j in range(2))
                for m in MODES
            ]
            lines.append(row(k, name, *counts))
    return [*lines, ""]


if __name__ == "__main__":
    run()
