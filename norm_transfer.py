"""Refit only RMS normalization gains in an independently deployable reduced model."""

import math
import random
import shutil
from contextlib import contextmanager

import block_response as base
import command_row as cmd
import depth_fit
import transfer
from binding_portable import checksum
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from skills_probe import digest
from width_study import read

b, h, e = cmd.b, cmd.h, cmd.e
SOURCE = cmd.SMALL
ROOT = b.BASE / "scales"
SEED = 410923
SETTINGS = {"seed": SEED, "epochs": 3, "lr": 0.025, "bound": 0.25, "batch": [12, 8]}
TEACHER = "gain-teacher"
PARENT = "gain-parent"
CALLS = "gain-calls"
ANSWERS = "gain-answers"
MIXED = {CALLS: "Teacher calls only", ANSWERS: "Teacher answers only"}
ORDERED = {
    "gain-before": "Original order, refitted",
    "gain-after": "All sorted, refitted",
}
PARENTS = {"gain-before": "cut-before", "gain-after": "cut-after"}
REPLAY = {
    "gain-replay-before": "Original order, transferred",
    "gain-replay-after": "All sorted, transferred",
}
PARENTS.update({"gain-replay-before": "cut-before", "gain-replay-after": "cut-after"})
GROUPS = {
    TEACHER: {
        TEACHER: "Teacher scales",
        "gain-attn": "Attention scales",
        "gain-ffn": "Feed-forward scales",
    },
    PARENT: {PARENT: "Parent scales"},
    **{k: {k: title} for k, title in {**MIXED, **ORDERED, **REPLAY}.items()},
}
FILES = {k: v for files in GROUPS.values() for k, v in files.items()}
SITES = {"attn": "input_layernorm", "ffn": "post_attention_layernorm"}


def marker(arm):
    return ROOT / (arm + ".json")


def path(k):
    if k not in FILES:
        raise ValueError("Unregistered scale transfer")
    return b.o.t.FOLDER / (k + ".gguf")


def lessons():
    scores = e.verify("teacher", "deliberating")
    paths = read(e.marker("teacher", "deliberating"))["rows"]
    catalog = read(e.SNAPSHOT)
    rows = []
    for q, path, score in zip(e.questions(), paths, scores, strict=True):
        if not score["minimal"]:
            continue
        history = []
        for kind, key, _ in path["actions"]:
            system, user = e.prompt(q, history, catalog)
            gold = {"facts": "FACT ", "web": "WEB ", "answer": ""}[kind] + key
            if kind == "answer":
                for tag, name in e.keys(q).items():
                    if e.source_text(catalog, tag, name) not in user:
                        raise ValueError("Ungrounded teacher answer")
            else:
                history.append((kind, key))
            rows.append({"system": system, "user": user, "gold": gold})
    maps = depth_fit.supervision()
    if len(rows) != 190 or len(maps["mapped"]) != 288 or maps["key"] != maps["mapped"]:
        raise ValueError("Unverified supervision")
    return maps["mapped"], rows


def lookup(split):
    fold = list(base.s.SPLITS).index(split)
    catalog = read(h.SNAPSHOT)
    return [
        e.prompt({**q, "need": need}, [], catalog, h.cards)
        for i, q in enumerate(h.questions()[:24])
        if (i // 2) % 2 == fold
        for need in ("web", "read")
    ]


def maps():
    data = base.match.make_cases(SEED + 1, 4, "scale")
    return {s: data[i * 36 : i * 36 + 36] for i, s in enumerate(base.s.SPLITS)}


def spec(arm):
    if arm not in GROUPS:
        raise ValueError("Unexpected supervision")
    cfg = b.checked(PARENTS.get(arm, SOURCE))
    return {
        "version": 1,
        "arm": arm,
        "settings": SETTINGS
        if arm not in REPLAY
        else {"updates": 0, "donor": checked(TEACHER)["sha256"]},
        "source": cfg["source"],
        "parent": cfg["sha256"],
        "before_cut": cfg["parent"],
        "parameters": cfg["parameters"],
        "bytes": cfg["bytes"],
        "labels": digest(lessons()),
        "evidence": h.validate(read(h.SNAPSHOT)),
        "panels": digest([maps(), [lookup(k) for k in base.s.SPLITS]]),
    }


def schedule(epoch):
    rng = random.Random(SEED + epoch)
    rules = rng.sample(range(288), 288)
    actions = rng.sample(range(288, 478), 190)
    return [rules[i * 12 : i * 12 + 12] + actions[i * 8 : i * 8 + 8] for i in range(24)]


def sites(engine):
    return {
        f"blk.{i}.{kind}_norm.weight": getattr(layer, attribute)
        for i, layer in enumerate(base.core.layers_of(engine))
        for kind, attribute in SITES.items()
    }


def subset(scales, k):
    if k not in FILES:
        raise ValueError("Unrecognized scale group")
    return {
        name: x
        for name, x in scales.items()
        if k in GROUPS or "." + k.removeprefix("gain-") + "_norm." in name
    }


def forward(engine, batch):
    inputs, (rows, positions, labels) = batch
    states = base.core.backbone_of(engine)(
        input_ids=inputs, use_cache=False
    ).last_hidden_state
    return engine.model.lm_head(states[rows, positions]).float(), labels


def control(engine, batches):
    import torch

    result = {}
    with torch.no_grad():
        for i in range(0, len(batches), 16):
            inputs = transfer.batch(
                batches[i : i + 16], engine.tok.pad_token_id, "cuda"
            )
            logits, _ = forward(engine, inputs)
            for j, values in enumerate(
                logits.argmax(1).split([len(y) for _, y in batches[i : i + 16]])
            ):
                result[i + j] = values.tolist()
    return result


def partition(arm, rows, items, parent):
    """Select whole replies, keeping exactly the same supervised token positions."""
    if arm not in MIXED or set(parent) != set(range(len(items))):
        raise ValueError("Unexpected assignment")
    counts = {k: 0 for k in ("rules", "card", "web", "answer")}
    chosen = {}
    for i, (row, (_, gold)) in enumerate(zip(rows, items, strict=True)):
        start = row["gold"].split()[0]
        kind = {"FACT": "card", "WEB": "web", "YES": "answer", "NO": "answer"}.get(
            start, "rules"
        )
        counts[kind] += sum(x != y for x, y in zip(gold, parent[i], strict=True))
        use_teacher = (arm == CALLS) == (kind in ("card", "web"))
        chosen[i] = gold if use_teacher else parent[i]
    return chosen, counts


def objective(losses, index, count, split=12):
    if not 0 < split < count:
        raise ValueError("Both domains required")
    import torch

    sizes = torch.bincount(index, minlength=count)
    weights = torch.where(index < split, 0.5 / split, 0.5 / (count - split))
    return (losses * weights / sizes[index]).sum()


@contextmanager
def trainable(modules):
    import torch
    from torch.nn.utils import parametrize

    class Gain(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.zeros_like(w, dtype=torch.float32))

        def forward(self, w):
            return (w.float() * (1 + SETTINGS["bound"] * self.delta.tanh())).to(w.dtype)

    installed = []
    params = []
    try:
        for mod in modules.values():
            gain = Gain(mod.weight)
            parametrize.register_parametrization(mod, "weight", gain)
            installed.append(mod)
            params.append(gain.delta)
        yield params
    finally:
        for mod in installed:
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)


def train(engine, modules, items, targets):
    import torch
    from torch.nn import functional as F

    history = []
    with trainable(modules) as params:
        opt = torch.optim.AdamW(
            params, lr=SETTINGS["lr"], betas=(0.9, 0.98), weight_decay=0.0, fused=True
        )
        steps = SETTINGS["epochs"] * 24
        for epoch in range(SETTINGS["epochs"]):
            for ids in schedule(epoch):
                step = len(history) + 1
                opt.param_groups[0]["lr"] = (
                    SETTINGS["lr"]
                    * min(1.0, step / 4)
                    * (0.55 + 0.45 * math.cos(math.pi * step / steps))
                )
                inputs = transfer.batch(
                    [items[i] for i in ids], engine.tok.pad_token_id, "cuda"
                )
                opt.zero_grad(set_to_none=True)
                logits, labels = forward(engine, inputs)
                if targets is not None:
                    labels = labels.new_tensor([v for i in ids for v in targets[i]])
                loss = objective(
                    F.cross_entropy(logits, labels, reduction="none"),
                    inputs[1][0],
                    len(ids),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                history.append(float(loss.detach()))
                if step == 1 or step % 12 == 0:
                    print("Scale fit", step, steps, round(history[-1], 4), flush=True)
        return {key: m.weight.detach().clone() for key, m in modules.items()}, history


@contextmanager
def apply(modules, values, *, activations=False):
    """Reroute the normalized output through a gain, or install its physical weight."""
    originals, handles = {}, []

    def multiply(w):
        def hook(module, inputs, outputs):
            return outputs * w

        return hook

    try:
        for k, w in values.items():
            mod = modules[k]
            originals[k] = mod.weight.detach().clone()
            if activations:
                mod.weight.fill_(1)
                handles.append(mod.register_forward_hook(multiply(w)))
            else:
                mod.weight.copy_(w)
        yield
    finally:
        for hook in handles:
            hook.remove()
        for k, w in originals.items():
            modules[k].weight.copy_(w)


def equal_outside(old, new, spans):
    with old.open("rb") as a, new.open("rb") as z:

        def verify(n):
            while n > 0:
                size = min(8 << 20, n)
                data = a.read(size)
                if len(data) != size or data != z.read(size):
                    raise ValueError("Unexpected byte change")
                n -= size

        for pos, data in sorted(spans):
            if pos < a.tell() or pos + len(data) > old.stat().st_size:
                raise ValueError("Invalid scale range")
            verify(pos - a.tell())
            a.seek(len(data), 1)
            if z.read(len(data)) != data:
                raise ValueError("Wrong gain bytes")
        verify(old.stat().st_size - a.tell())
        if z.read(1):
            raise ValueError("Scale file grew")


def export(g, cfg, k, current, values, *, source=None, destination=None):
    import torch

    file = path(k) if destination is None else destination
    tmp = file.with_suffix(".partial")
    src = b.path(PARENTS.get(k, SOURCE)) if source is None else source
    if checksum(src) != cfg["parent"]:
        raise ValueError("Wrong scale source")
    book = b.f.o.table(g.GGUFReader(str(src)))
    shutil.copyfile(src, tmp)
    spans = []
    changed = 0
    with tmp.open("r+b") as out:
        for key, w in values.items():
            t = book[key]
            if t.tensor_type.name != "F32" or int(t.n_elements) != b.f.HIDDEN:
                raise ValueError("Expected F32 gains")
            old = current[key].weight
            if not torch.equal(
                torch.from_numpy(t.data.copy().reshape(-1)).to(old), old
            ):
                raise ValueError("Wrong initial scale")
            changed += int((w != old).sum())
            raw = w.float().cpu().numpy().tobytes()
            if len(raw) != t.n_bytes or not torch.isfinite(w).all():
                raise ValueError("Invalid vector")
            offset = int(t.data_offset)
            spans.append((offset, raw))
            out.seek(offset)
            out.write(raw)
    equal_outside(src, tmp, spans)
    if not changed or tmp.stat().st_size != cfg["bytes"]:
        raise ValueError("Invalid scale edit")
    reloaded = b.f.o.table(g.GGUFReader(str(tmp)))
    decoded = {
        key: base.tensors.decode(reloaded[key], "cuda").reshape(-1) for key in values
    }
    if any(not torch.equal(decoded[name], w) for name, w in values.items()):
        raise ValueError("Changed scales on readback")
    sha = checksum(tmp)
    tmp.replace(file)
    meta = {
        **cfg,
        "sha256": sha,
        "format": k,
        "changed": changed,
        "vectors": len(values),
    }
    write(file.with_suffix(".json"), meta)
    return decoded, meta


def evaluate(engine, g, cfg, modules, scales, panels, raw):
    import torch

    results = {}
    for k in GROUPS[cfg["arm"]]:
        active = subset(scales, k)
        with apply(modules, active, activations=True):
            hooked = base.logits(engine, panels)
        base.check_equal(raw, base.logits(engine, panels))
        weights, meta = export(g, cfg, k, modules, active)
        with apply(modules, weights):
            physical = base.logits(engine, panels)
        base.check_equal(raw, base.logits(engine, panels))
        if any(
            not torch.isfinite(z).all() for batch in physical.values() for z in batch
        ):
            raise ValueError("Nonfinite scores")
        results[k] = {
            "meta": meta,
            "match": base.compare(hooked, physical),
            "active": base.measurements(hooked, panels),
            "physical": base.measurements(physical, panels),
        }
        print("Verified scale edit", k, results[k]["match"], flush=True)
    return results


def reconstruction(arm):
    source = PARENTS.get(arm, SOURCE)
    if arm in PARENTS:
        import paired_files

        cfg, plan = paired_files.settings(source)
        return source, b.o.t.path(cfg["order"]), plan
    return source, b.o.path(b.SOURCE), read(b.DONE)["records"]


def run(arm):
    import torch

    cfg = spec(arm)
    source, original, plan = reconstruction(arm)
    engine, fp = base.load_checked(b.o.t.SOURCE)
    if fp != cfg["source"]:
        raise ValueError("Different original")
    engine.model.requires_grad_(False)
    native = host_snapshot(engine.model)
    initial = base.core.remember(engine)
    g = base.tensors.library()
    torch.manual_seed(SEED)
    rows = [row for group in lessons() for row in group]
    items = [transfer.encode(engine.tok, row) for row in rows]
    try:
        with torch.no_grad():
            base.parent(engine, base.decode(g, original, cfg["before_cut"]))
            targets = control(engine, items) if arm == PARENT or arm in MIXED else None
            if arm in MIXED:
                checked(PARENT)
                if arm == ANSWERS:
                    checked(CALLS)
                reference = read(marker(PARENT))["data"]
                parent_digest = digest(targets)
                targets, diffs = partition(arm, rows, items, targets)
                if sum(diffs.values()) != reference["tokens"] - reference["agreement"]:
                    raise ValueError("Parent responses changed")
                print("Differences by reply", diffs, flush=True)
            if targets is not None:
                same = sum(
                    x == z
                    for i, (_, answers) in enumerate(items)
                    for x, z in zip(answers, targets[i], strict=True)
                )
                print("Training agreement with teacher", same, flush=True)
            indices = base.coordinates(plan, source, "cuda")
            base.core.restore(
                engine,
                base.condensed(
                    engine, base.decode(g, b.path(source), cfg["parent"]), indices
                ),
            )
            before = fingerprint(engine.model)
            probes = base.s.prepare(engine.tok, lookup)
            panels = {
                k: (probes[k], list(base.s.m.batches(engine.tok, qs)))
                for k, qs in maps().items()
            }
            raw = base.logits(engine, panels)
        modules = sites(engine)
        if len(modules) != 52:
            raise ValueError("Unexpected normalization layout")
        if arm in REPLAY:
            from repair_order import copy_gains

            scales, history = copy_gains(g, modules, cfg["settings"]["donor"]), []
        else:
            scales, history = train(engine, modules, items, targets)
        with torch.no_grad():
            base.check_equal(raw, base.logits(engine, panels))
            data = {
                "base": base.measurements(raw, panels),
                "loss": history,
                "tokens": sum(len(y) for _, y in items),
                "agreement": None if targets is None else same,
                "files": evaluate(engine, g, cfg, modules, scales, panels, raw),
            }
            if arm in MIXED:
                data.update(disagreements=diffs, parent_digest=parent_digest)
                if arm == ANSWERS:
                    other = read(marker(CALLS))["data"]
                    if (
                        other["disagreements"] != diffs
                        or other["parent_digest"] != parent_digest
                        or same + other["agreement"]
                        != reference["tokens"] + reference["agreement"]
                    ):
                        raise ValueError("Noncomplementary supervision")
            if fingerprint(engine.model) != before:
                raise ValueError("Reduced model rollback failed")
    finally:
        with torch.no_grad():
            base.core.restore(engine, initial)
            for key, w in engine.model.named_parameters():
                w.copy_(native[key])
    if fingerprint(engine.model) != fp or checksum(b.path(source)) != cfg["parent"]:
        raise ValueError("Failed source verification")
    write(marker(arm), {"spec": cfg, "data": data, "digest": digest(data)})


def checked(k):
    arm = next(arm for arm, keys in GROUPS.items() if k in keys)
    rec = read(marker(arm))
    cfg = spec(arm)
    data = rec["data"]
    meta = read(path(k).with_suffix(".json"))
    if (
        rec["spec"] != cfg
        or digest(data) != rec["digest"]
        or data["files"].keys() != GROUPS[arm].keys()
        or len(data["loss"]) != (0 if arm in REPLAY else 24 * SETTINGS["epochs"])
        or meta != data["files"][k]["meta"]
        or any(meta[j] != v for j, v in cfg.items())
        or meta["format"] != k
        or meta["vectors"] != (52 if k == arm else 26)
        or not 0 < meta["changed"] <= meta["vectors"] * b.f.HIDDEN
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Invalid scale study")
    return meta


def jobs(*, mixed=False, orders=False, replay=False):
    from campaign import Work

    for arm, files in GROUPS.items():
        if (
            (arm in MIXED) != mixed
            or (arm in ORDERED) != orders
            or (arm in REPLAY) != replay
        ):
            continue
        deps = (marker(PARENT),) if mixed else ()
        if orders or replay:
            deps += (b.EXTRA_DONE, marker(TEACHER))
        if arm == ANSWERS:
            deps += (marker(CALLS),)
        yield Work(
            arm + ("-copy" if replay else "-fit"),
            marker(arm),
            ("./torch-run", "norm_transfer.py", arm),
            (b.DONE, e.marker("teacher", "deliberating"), h.SNAPSHOT, *deps),
        )
        for k in files:
            yield from trials(k, arm, "direct")


def trials(k, arm, mode):
    from campaign import Work

    if k not in GROUPS[arm] or mode not in e.pr.MODES:
        raise ValueError("Unknown deployment trial")
    for study, panel in (("records", h), ("rules", cmd.rules)):
        yield Work(
            k + "-" + study + "-" + mode,
            panel.marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "block_trial.py",
                k,
                study,
                mode,
            ),
            (
                marker(arm),
                panel.marker(PARENTS.get(k, SOURCE), mode),
                panel.marker("teacher", mode),
            ),
        )


def deliberating():
    for arm in (TEACHER, *ORDERED, PARENT):
        yield from trials(arm, arm, "deliberating")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=GROUPS)
    arm = parser.parse_args().arm
    if not marker(arm).exists():
        run(arm)
    for k in GROUPS[arm]:
        checked(k)
