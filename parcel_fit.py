"""Map missing assignments causally, then refit four layers under a fixed budget."""

import math
import random
from statistics import mean

import binding_routes as tasks
import card_order_fit as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

PARENT = "stream-cut-both"
DONE = tasks.ROOT / "fit.json"
SEED = 542887
SITES = 4
ARMS = tasks.ARMS
PANELS = ("Discovery", "New parcels", "Trains")
TRAIN_SYSTEM = "Three trains use three different platforms, one per train. Follow the requested output format."


def single(question):
    body, query = question.rsplit("Give the parcel labels for bays ", 1)
    return body + f"Which parcel goes to bay {query[0]}? Give only the letter."


def wording(question):
    return (
        question.replace("Parcels are", "Trains are")
        .replace("Parcel ", "Train ")
        .replace(" goes to bay ", " stops at platform ")
        .replace("Which parcel stops at platform", "Which train stops at platform")
    )


def probes():
    output = {}
    for name, start in zip(PANELS, (0, 32, 48), strict=True):
        rows = []
        for group in tasks.groups()[start : start + 12]:
            keys = group[0][0].splitlines()[0].split()[2:]
            for hidden, _, answer in group:
                q = single(hidden)
                s = tasks.SYSTEM
                if name == "Trains":
                    q, s = wording(q), TRAIN_SYSTEM
                rows.append((s, q, answer[0], "".join(keys).rstrip(".")))
        output[name] = rows
    if len({v[1] for block in output.values() for v in block}) != 144:
        raise ValueError("Overlapping map questions")
    return output


def schedule():
    _, eligible, answers = tasks.checked()
    if not eligible:
        raise ValueError("No complete demonstrations")
    selected = []
    rng = random.Random(SEED)
    while len(selected) < f.p.STEPS:
        selected.extend(rng.sample(eligible, len(eligible)))
    # Each group has the same outputs whether the third assignment is supplied or inferred.
    rows = []
    training = tasks.training()
    for i in selected[: f.p.STEPS]:
        batch = []
        for (hidden, shown, answer), record in zip(
            training[i], answers[i], strict=True
        ):
            if not record[2] or record[0].strip() != answer:
                raise ValueError("Invalid training response")
            y = record[0].strip()
            batch.extend([(hidden, shown, y), (single(hidden), single(shown), y[0])])
        rows.append(batch)
    return selected[: f.p.STEPS], rows


def config():
    parent = f.info(PARENT)
    return {
        "version": 1,
        "base": f.s.n.b.checked(f.s.n.SOURCE)["sha256"],
        "parent": parent["sha256"],
        "bytes": parent["bytes"],
        "teacher": digest(read(tasks.TEACHER)),
        "examples": digest(schedule()),
        "panels": digest(probes()),
        "guard": digest(f.p.guards()),
        "lr": f.p.LR,
        "steps": f.p.STEPS,
        "seed": SEED,
        "rank": f.s.d.RANK,
        "sites": SITES,
    }


def encode(tok, rows, shown):
    return [
        [
            f.s.n.transfer.encode(
                tok, {"system": tasks.SYSTEM, "user": item[int(shown)], "gold": item[2]}
            )
            for item in group
        ]
        for group in rows
    ]


def panel(tok, rows):
    import torch

    ids = f.h.c.batch(tok, [(s, q) for s, q, _, _ in rows])
    labels = []
    for _, _, right, keys in rows:
        if len(keys) != 3 or len(set(keys)) != 3 or right not in keys:
            raise ValueError("Missing parcel")
        options = [
            tok.encode(" " + k, add_special_tokens=False)
            for k in right + keys.replace(right, "")
        ]
        if any(len(x) != 1 for x in options) or len({v[0] for v in options}) != 3:
            raise ValueError("Expected single-token labels")
        labels.append([v[0] for v in options])
    return ids, torch.tensor(labels, device=ids[0].device)


def readout(engine, encoded, sites=()):
    import torch

    (ids, ends), labels = encoded
    x = []
    # The paired exchange takes 24 rows. Keep each quadruple together.
    for start in (0, 24):
        batch = ids[start : start + 24], ends[start : start + 24]
        with f.h.exchange(engine, sites, batch[1]):
            logits = f.s.n.base.s.last(engine, batch)
        gold = labels[start : start + 24]
        options = logits.gather(1, gold)
        margin = options[:, 0] - options[:, 1:].logsumexp(1)
        x.append(torch.stack((margin, (logits.argmax(1) == gold[:, 0]).float()), 1))
    return torch.cat(x).view(12, 4, 2)


def effects(base, exchanged):
    diff = base[:, :, 0] - exchanged[:, :, 0]
    switch = diff[:, :2].mean(1)
    stable = diff[:, 2:].abs().mean(1)
    return (switch - stable).tolist()


def select(values):
    if len(values) != 26 or not all(math.isfinite(v) for v in values):
        raise ValueError("Incomplete intervention scan")
    high = sorted(sorted(range(26), key=values.__getitem__, reverse=True)[:SITES])
    # Random sites are drawn within the same depth bands as the selected layers.
    rng = random.Random(SEED)
    control = []
    for i in high:
        band = [
            j
            for j in range(26)
            if j // 7 == i // 7 and j not in control and j not in high
        ]
        if not band:
            band = [j for j in range(26) if j not in control and j not in high]
        control.append(rng.choice(band))
    return {"selected": high, "random": sorted(control)}


def accuracy(values):
    ok = values[:, :, 1].bool()
    return [
        int(ok.sum()),
        int(ok[:, :2].all(1).sum()),
        int(ok[:, 2:].all(1).sum()),
        int(ok.all(1).sum()),
    ]


def map_sites(engine, panels, before):
    train = PANELS[0]
    estimates = [
        mean(effects(before[train], readout(engine, panels[train], [i])))
        for i in range(26)
    ]
    sites = select(estimates)
    trials = {}
    for name, data in panels.items():
        trials[name] = {
            k: effects(before[name], readout(engine, data, ids))
            for k, ids in sites.items()
        }
    return {"effects": estimates, "sites": sites, "trials": trials}


def run():
    import torch

    cfg = config()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    with f.s.card_focus.deployed(f.s.n.SOURCE) as (engine, g), torch.no_grad():
        parent = f.r.b.load_adapter(g, f.path(PARENT), cfg["parent"], f.s.n.b.WIDTH)
        panels = {name: panel(engine.tok, v) for name, v in probes().items()}

        def predict():
            return {name: readout(engine, value) for name, value in panels.items()}

        def compare(saved):
            if not all(torch.equal(saved[n], v) for n, v in predict().items()):
                raise ValueError("Prediction replay failed")

        initial = predict()
        with f.s.d.install(engine, parent):
            before = predict()
            data = map_sites(engine, panels, before)
            indices = sorted(set().union(*data["sites"].values()))
            guards = f.p.capture(engine, f.p.encode(engine.tok, f.p.guards()), indices)
            compare(before)
            print("Sites", data["sites"], flush=True)
        data["edits"] = {}
        data["scores"] = {
            k: {n: accuracy(v) for n, v in record.items()}
            for k, record in (("cut", initial), (PARENT, before))
        }
        _, training = schedule()
        for k in ARMS:
            torch.manual_seed(SEED)
            sites = data["sites"]["random" if k.endswith("random") else "selected"]
            anchors = {i: guards[i] for i in sites}
            examples = encode(engine.tok, training, k.endswith("shown"))
            result, losses, ranks = f.p.update(
                engine, parent, {"layers": sites, "protected": True}, examples, anchors
            )
            for i, ((a, b), (u, v)) in enumerate(zip(parent, result, strict=True)):
                if not torch.equal(b, v) or torch.equal(a, u) == (i in sites):
                    raise ValueError("Changed the wrong weights")
            with f.s.d.install(engine, result):
                current = predict()
            fresh = f.s.d.export(g, f.path(k), result)
            with f.s.d.install(engine, fresh):
                compare(current)
            compare(initial)
            with f.s.d.install(engine, parent):
                compare(before)
            data["scores"][k] = {n: accuracy(v) for n, v in current.items()}
            data["edits"][k] = {
                "sha256": checksum(f.path(k)),
                "bytes": f.path(k).stat().st_size,
                "layers": sites,
                "loss": losses,
                "ranks": list(ranks.values()),
                "drift": f.p.drift(fresh, parent, anchors),
            }
            print(k, data["scores"][k], flush=True)
    if cfg != config():
        raise ValueError("Changed calibration")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(cfg, data):
    if data["sites"] != select(data["effects"]) or set(data["trials"]) != set(PANELS):
        raise ValueError("Changed layer selection")
    for trial in data["trials"].values():
        if set(trial) != set(data["sites"]) or any(
            len(v) != 12 or not all(map(math.isfinite, v)) for v in trial.values()
        ):
            raise ValueError("Unpaired trial")
    if set(data["edits"]) != set(ARMS) or set(data["scores"]) != {"cut", PARENT, *ARMS}:
        raise ValueError("Missing comparison")
    for result in data["scores"].values():
        if set(result) != set(PANELS):
            raise ValueError("Missing panel")
        for correct, switch, stable, both in result.values():
            if (
                not 0 <= both <= min(switch, stable)
                or switch + stable - both > 12
                or not 2 * (switch + stable) <= correct <= 24 + switch + stable
            ):
                raise ValueError("Inconsistent decision counts")
    if (
        len({v["sha256"] for v in data["edits"].values()} | {cfg["parent"]})
        != len(ARMS) + 1
    ):
        raise ValueError("Duplicate edits")
    for k, v in data["edits"].items():
        if (
            v["bytes"] != cfg["bytes"]
            or f.path(k).stat().st_size != v["bytes"]
            or checksum(f.path(k)) != v["sha256"]
            or v["layers"]
            != data["sites"]["random" if k.endswith("random") else "selected"]
            or len(v["loss"]) != cfg["steps"]
            or not all(0 <= x < 1e4 for x in v["loss"])
            or len(v["ranks"]) != SITES
            or len(v["drift"]) != SITES
            or not all(0 < x < f.s.n.b.WIDTH for x in v["ranks"])
            or not all(math.isfinite(x) for x in v["drift"])
        ):
            raise ValueError("Invalid action edit")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed parcel study")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "parcel-fit",
        DONE,
        ("./torch-run", "parcel_fit.py"),
        (tasks.TEACHER, f.receipt(PARENT)),
    )


if __name__ == "__main__":
    run()
