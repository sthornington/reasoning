"""Translate the wider student's average digit response into standalone weights."""

from contextlib import contextmanager

import digit_read as f
import trained_order
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, s, b = f.r, f.s, f.b
ROOT = f.ROOT / "edits"
DONE = ROOT / "results.json"
FILES = {
    "units-real": "1.71B, digit mean",
    "units-shift": "1.71B, offset digit",
    "units-invert": "1.71B, opposite digit signal",
}


def path(k):
    if k not in FILES:
        raise ValueError("Unknown refit")
    return ROOT / (k + ".gguf")


@trained_order.source_snapshot()
def config():
    # The only cross-model features used by the edit come from calibration.
    source = f.checked()
    return {
        "version": 1,
        "origin": f.config()["model"],
        "training": source["sha256"],
        "sites": list(f.SITES),
        "tokens": f.PINNED,
        "shift": 5,
        "weight": r.WEIGHT,
        "ridge": r.RIDGE,
        "rank": s.d.RANK,
    }


def targets(outputs, digits, arm):
    import torch
    import torch.nn.functional as F

    if arm not in FILES or len(outputs) != len(digits) or len(digits) != f.SPLIT:
        raise ValueError("Wrong refit data")
    group = torch.tensor(digits, device=outputs.device)
    basis = F.one_hot(group, 10).float()
    if not (basis.sum(0) == f.SPLIT // 10).all():
        raise ValueError("Unbalanced digit targets")
    means = (basis.T @ outputs.float()) / (f.SPLIT // 10)
    means -= means.mean(0)
    if arm == "units-shift":
        return means[(group + 5) % 10]
    return means[group] * (-1 if arm == "units-invert" else 1)


def fit(old, training, guards, arm):
    import torch

    digits = [y for _, y in f.labels(f.cases()[: f.SPLIT])]
    fitted = list(old)
    for i in f.SITES:
        x = training[f"states.{i}"]
        if len(x) != f.SPLIT or x.shape[1] != 3 or len(guards[i]) != 320:
            raise ValueError("Missing protected positions")
        anchors = torch.cat([x[:, 0], x[:, 1], guards[i]])
        changes = targets(training[f"donor.{i}"], digits, arm)
        fitted[i] = r.fit_change(old[i], x[:, 2], anchors, changes)
    return fitted


@contextmanager
def last_only(engine, old, new, rows):
    """Use the new adapter on the last position while preserving all earlier ones."""
    import torch

    layers = s.n.base.core.layers_of(engine)
    ends = torch.tensor([len(x) - 1 for x, _, _ in rows], device=old[0][0].device)
    handles = []

    def hook(i):
        def change(module, args, out):
            lo = cursors[i]
            hi = lo + len(out)
            key = (torch.arange(len(out), device=out.device), ends[lo:hi])
            initial = s.d.adapter(args[0], *old[i])
            if i in f.SITES:
                initial[key] = s.d.adapter(args[0], *new[i])[key]
            cursors[i] = hi
            return out + initial

        return change

    cursors = dict.fromkeys(range(len(old)), 0)
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_hook(hook(i)))
        yield
        if set(cursors.values()) != {len(rows)}:
            raise ValueError("Incomplete intervention")
    finally:
        for h in handles:
            h.remove()


def evaluate(engine, rows):
    predictions = []
    for start in range(0, len(rows), 16):
        group = rows[start : start + 16]
        batch = s.n.transfer.batch(
            [(x, [2]) for x, _, _ in group], engine.tok.pad_token_id, "cuda"
        )
        logits, _ = s.n.forward(engine, batch)
        predictions.extend(logits.argmax(1).tolist())
    return predictions


def counts(pred, rows):
    return f.accuracy(pred, [target for _, _, target in rows])


def run():
    import torch
    from safetensors.torch import load_file

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    calibration = load_file(str(f.TRAIN), device="cuda")
    origin = cfg["origin"]
    with torch.no_grad(), b.narrow(origin["origin"]) as (engine, g):
        rows = f.material(engine.tok)
        if digest(rows) != f.PINNED:
            raise ValueError("Changed decision positions")
        test = rows[f.SPLIT :]
        items = s.lessons.encode_all(engine.tok, s.lessons.lessons())
        if digest(items) != s.checked("steps")["batches"]:
            raise ValueError("Missing tool anchors")
        anchor_inputs = [x for _, extra in items for x, _ in extra]
        old = b.load_adapter(g, r.n.path(r.PARENT), origin["parent"], b.fold.WIDTH)
        probe = test[:16]
        initial = evaluate(engine, probe)
        with s.d.install(engine, old):
            guards = [v[0] for v in b.capture(engine, (anchor_inputs,))]
            baseline = evaluate(engine, test)
        ref = read(f.DONE)["data"]
        if counts(baseline, test) != ref["small"]["natural"]:
            raise ValueError("Changed baseline")
        data = {"parent": counts(baseline, test), "edits": {}}
        for arm in FILES:
            fitted = fit(old, calibration, guards, arm)
            with last_only(engine, old, fitted, test):
                last = evaluate(engine, test)
            with s.d.install(engine, fitted):
                result = evaluate(engine, test)
            saved = s.d.export(g, path(arm), fitted)
            with s.d.install(engine, saved):
                if result != evaluate(engine, test):
                    raise ValueError("Reload changed answers")
            if evaluate(engine, probe) != initial:
                raise ValueError("Rollback failed")
            data["edits"][arm] = {
                "last": counts(last, test),
                "all": counts(result, test),
                "sha256": checksum(path(arm)),
                "bytes": path(arm).stat().st_size,
            }
            print(arm, "verified", counts(last, test), counts(result, test), flush=True)
        with s.d.install(engine, old):
            if evaluate(engine, test) != baseline:
                raise ValueError("Parent rollback failed")
    if cfg != config():
        raise ValueError("Changed parent")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def validate(data):
    if (
        set(data["edits"]) != set(FILES)
        or data["parent"] != read(f.DONE)["data"]["small"]["natural"]
    ):
        raise ValueError("Incomplete controls")
    for k, edit in data["edits"].items():
        if (
            edit["bytes"] != r.n.path(r.PARENT).stat().st_size
            or edit["bytes"] != path(k).stat().st_size
            or edit["sha256"] != checksum(path(k))
        ):
            raise ValueError("Different adapter")
        for key in ("last", "all"):
            v = edit[key]
            if len(v) != 4 or any(
                not (0 <= a <= 100 and max(0, a - 50) <= p <= a // 2) for a, p in v
            ):
                raise ValueError("Invalid intervention score")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["digest"] != digest(data) or doc["config"] != config():
        raise ValueError("Changed refit")
    validate(data)
    return data


def job():
    from campaign import Work

    return Work("refit-own-digits", DONE, ("./torch-run", "digit_edit.py"), (f.DONE,))


if __name__ == "__main__":
    run()
