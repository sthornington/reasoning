"""Test channel ordering across operations and depths in saved training states."""

import digit_read as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = f.ROOT / "geometry.json"
WIDTH = 256
SEED = 910822
ORDERS = ("answer", "operand", "energy", "permuted", "random")
FEATURES = ("donor", "all", *ORDERS)


def config():
    doc = read(f.DONE)
    cfg = doc["config"]
    if (
        digest(doc["data"]) != doc["digest"]
        or cfg["tokens"] != f.PINNED
        or cfg["data"] != digest(f.cases())
        or cfg["sites"] != list(f.SITES)
        or checksum(f.TRAIN) != doc["data"]["sha256"]
    ):
        raise ValueError("Changed training states")
    f.validate(doc["data"])
    return {
        "version": 1,
        "states": doc["data"]["sha256"],
        "panels": cfg["data"],
        "width": WIDTH,
        "alpha": f.ALPHA,
        "seed": SEED,
        "layers": list(f.SITES),
    }


def classes(v):
    import torch.nn.functional as F

    if v.ndim != 1 or len(v) != 100:
        raise ValueError("Incomplete split")
    a = F.one_hot(v, 10).double()
    if not (a.sum(0) == 10).all():
        raise ValueError("Unbalanced class sizes")
    return a


def order(x, labels, seed, width=WIDTH):
    import torch

    if (
        len(x) != 100
        or labels.shape != (100, 2)
        or not 0 < width <= x.shape[1]
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid ordering inputs")
    x = x.double()
    centered = x - x.mean(0)
    energy = x.square().sum(0)
    var = centered.square().sum(0)
    rng = torch.Generator().manual_seed(seed)

    def top(score):
        return torch.argsort(score, descending=True, stable=True)[:width]

    def separation(v):
        means = classes(v).T @ centered / 10
        explained = 10 * means.square().sum(0)
        return top(explained / (var + 0.01 * var.mean() + 1e-14))

    return {
        "answer": separation(labels[:, 1]),
        "operand": separation(labels[:, 0]),
        "energy": top(energy),
        "permuted": separation(labels[torch.randperm(len(labels), generator=rng), 1]),
        "random": torch.randperm(x.shape[1], generator=rng)[:width],
    }


def counts(train, target, test, gold):
    logits = f.decode(train, classes(target), test)
    hits = logits.argmax(1) == gold
    return [int(hits.sum()), int(hits.view(-1, 2).all(1).sum())]


def evaluate(small, donor, labels, seed):
    # All statistics and rankings use the opposite depth only. Both transfer
    # tests share each scoring panel, including its ordering and target IDs.
    if (
        small.shape != (400, 2048)
        or donor.shape != (400, 3072)
        or labels.shape != (400, 2)
    ):
        raise ValueError("Unexpected stored calibration shape")
    answer = labels[:, 1]
    selections = {}
    stats = []
    for j in range(4):
        sl = slice(100 * j, 100 * j + 100)
        selections[j] = order(small[sl], labels[sl], seed + j)
    for dst in range(4):
        test = slice(100 * dst, 100 * dst + 100)
        row = {}
        for offset, which in ((2, "same"), (3, "cross")):
            src = dst ^ offset
            train = slice(100 * src, 100 * src + 100)
            item = {}
            for key in FEATURES:
                x = donor if key == "donor" else small
                if key in ORDERS:
                    x = x[:, selections[src][key]]
                item[key] = counts(x[train], answer[train], x[test], answer[test])
            item["overlap"] = {
                k: len(
                    set(selections[src][k].tolist()) & set(selections[dst][k].tolist())
                )
                for k in ORDERS
            }
            row[which] = item
        stats.append(row)
    return stats


def validate(data):
    if set(data) != set(map(str, f.SITES)):
        raise ValueError("Incomplete layer results")
    for rows in data.values():
        if len(rows) != 4:
            raise ValueError("Wrong split")
        for row in rows:
            if set(row) != {"same", "cross"}:
                raise ValueError("Incorrect transfer directions")
            for result in row.values():
                if set(result) != {*FEATURES, "overlap"} or set(
                    result["overlap"]
                ) != set(ORDERS):
                    raise ValueError("Missing feature sets")
                for name in FEATURES:
                    n, p = result[name]
                    if not 0 <= n <= 100 or not max(0, n - 50) <= p <= n // 2:
                        raise ValueError("Incorrect pair count")
                if not all(0 <= n <= WIDTH for n in result["overlap"].values()):
                    raise ValueError("Bad intersection")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed geometry results")
    validate(doc["data"])
    return doc["data"]


def run():
    import torch
    from safetensors.torch import load_file

    cfg = config()
    saved = load_file(str(f.TRAIN), device="cpu")
    labels = torch.tensor(f.labels(f.cases()[: f.SPLIT]))
    data = {}
    for i in f.SITES:
        data[str(i)] = evaluate(
            saved[f"states.{i}"][:, 2].float(),
            saved[f"donor.{i}"].float(),
            labels,
            SEED + 4 * i,
        )
        print("Layer", i, flush=True)
    if cfg != config():
        raise ValueError("Training states changed")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    if checked() != data:
        raise ValueError("Changed replay")


def job():
    from campaign import Work

    return Work(
        "digit-channel-order", DONE, ("./torch-run", "digit_geometry.py"), (f.DONE,)
    )


def report():
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "## Can a channel ranking transfer between arithmetic tasks?",
        "",
        "These [diagnostic classifiers](ACTIVATIONS.md#does-an-ordering-by-answer-digit-transfer-between-tasks) use the original 400 training examples. Each fit uses 100 questions from one task at one depth. We test on a different depth of the same task or switch both depth and task. We repeat for all four test blocks, supplying reference work and the preceding digits. The classifiers predict the last digit. Counts are out of 400, with 40 expected from random guessing. The rows share examples.",
        "",
        "Wide uses the wider model's full feed-forward output. Small uses all 2,048 inputs to the small down projection. Each remaining column keeps 256 of those inputs, selected on the fitting block. Answer and Operand rank by the fraction of variance explained by the corresponding digit. Energy ranks by squared magnitude. Permuted uses shuffled answer labels for selection. Random uses a fixed seed. All classifiers learn the original labels. No weights are removed.",
    ]
    for n, title in enumerate(
        ("Correct digits out of 400", "Complete pairs out of 200")
    ):
        lines += [
            "",
            "### " + title,
            "",
            "| Layer | Task | Wide | Small | Answer | Operand | Energy | Permuted | Random |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, rows in data.items():
            for mode, title in (("same", "Same"), ("cross", "Changed")):
                lines.append(
                    row(
                        k,
                        title,
                        *(sum(r[mode][key][n] for r in rows) for key in FEATURES),
                    )
                )
    lines.extend(
        [
            "",
            "### Do the same channels recur?",
            "",
            "The intersection counts channels in both top 256 sets. Chance overlap averages 32. Same-task rows compare depths three and five for that task. The other rows compare the indicated task at depth three with the opposite task at depth five.",
            "",
            "| Layer | Depth three | Depth five | Answer | Operand | Energy | Permuted | Random |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, rows in data.items():
        for j, op in enumerate(("Subtract", "Add")):
            for mode, second in (("same", op), ("cross", ("Add", "Subtract")[j])):
                lines.append(
                    row(
                        k,
                        op,
                        second,
                        *(rows[j][mode]["overlap"][key] for key in ORDERS),
                    )
                )
    return [*lines, ""]


if __name__ == "__main__":
    run()
