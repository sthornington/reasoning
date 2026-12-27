"""Transfer one catalog decision to a tied row in two organized GGUF models."""

import shutil
from contextlib import contextmanager

import block_response as base
import held_rules as rules
from binding_portable import checksum
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from skills_probe import digest
from width_study import read

b = base.b
h = b.h
e = h.e
LEAD = b.SOURCE
SMALL = "cut-joint"
FAMILIES = {
    LEAD: {"cmd-contrast": "Q3 conditional", "cmd-mean": "Q3 mean"},
    SMALL: {"cmd-small": "Joint conditional", "cmd-base": "Joint mean"},
}
LABELS = {k: v for d in FAMILIES.values() for k, v in d.items()}
ROOT = b.BASE / "commands"
TOKEN = 19267
MARGIN = 4.0
RIDGE = 0.005
TABLE = "token_embd.weight"


def marker(source):
    return ROOT / (source + ".json")


def path(k):
    if k not in LABELS:
        raise ValueError("Unknown command transfer")
    return b.o.t.FOLDER / (k + ".gguf")


def examples(fit):
    """Only teacher-verified training histories. No teacher traces on validation."""
    if fit:
        scores = e.verify("teacher", "deliberating")
        traces = read(e.marker("teacher", "deliberating"))["rows"]
        tasks, catalog, directory = e.questions(), read(e.SNAPSHOT), e.task
    else:
        tasks, catalog, directory = h.questions(), read(h.SNAPSHOT), h.cards
        h.validate(catalog)
    entries = []
    for i, q in enumerate(tasks):
        if fit and not scores[i]["minimal"]:
            continue
        calls = [(kind, e.keys(q)[kind]) for kind in e.NEEDS[q["need"]]]
        if fit and [tuple(a[:2]) for a in traces[i]["actions"][:-1]] != calls:
            raise ValueError("Unverified requests")
        for step in range(len(calls) + 1):
            ask = step < len(calls) and calls[step][0] == "facts"
            prompt = e.prompt(q, calls[:step], catalog, directory)
            entries.append((prompt, q["name"] if ask else None, step))
    return entries


def spec(source):
    info = b.o.checked(source) if source == LEAD else b.checked(source)
    return {
        "version": 1,
        "source": source,
        "parent": info["sha256"],
        "bytes": info["bytes"],
        "parameters": info["parameters"],
        "teacher": read(e.marker("teacher", "deliberating"))["digest"],
        "train": digest(examples(True)),
        "check": digest(examples(False)),
        "token": TOKEN,
        "margin": MARGIN,
        "ridge": RIDGE,
        "library": checksum(b.f.o.LIB),
    }


def encode(tok, entries):
    from transfer import encode as tokenize

    result = []
    for (system, question), name, step in entries:
        ids, target = tokenize(
            tok, {"system": system, "user": question, "gold": "FACT " + (name or "")}
        )
        if (
            target[:2] != [TOKEN, 4061]
            or target[-1] != 2
            or ids[-4:] != [34, 35, 6566, 1058]
        ):
            raise ValueError("Changed command format")
        if name:
            result.append((ids + target[:-1], target, "ask"))
        else:
            result.append((ids, [-1], "after" if step else "given"))
    return result


def capture(engine, examples):
    import torch

    states, targets, groups = [], [], []
    for pos in range(0, len(examples), 16):
        batch = examples[pos : pos + 16]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x, _, _ in batch], batch_first=True
        ).cuda()
        x = base.core.backbone_of(engine)(
            input_ids=ids, use_cache=False
        ).last_hidden_state
        for i, (seq, target, kind) in enumerate(batch):
            first = len(seq) - len(target)
            states.append(x[i, first : len(seq)].clone())
            groups.append((kind, len(target)))
            targets.extend(target)
    return torch.cat(states), torch.tensor(targets, device="cuda"), groups


def directions(x, positive, gains):
    """Dual ridge and a mean direction with equal average fitted positive gain."""
    import torch

    if not positive.any() or positive.all() or len(gains) != int(positive.sum()):
        raise ValueError("Need both training conditions")
    x = x.double()
    gram = x @ x.T
    lam = RIDGE * gram.diagonal().mean()
    gram.diagonal().add_(lam)
    y = x.new_zeros(len(x))
    y[positive] = gains.double()
    conditional = x.T @ torch.linalg.solve(gram, y)
    mean = x[positive].mean(0)
    plain = mean * ((mean @ conditional) / (mean @ mean))
    result = torch.stack([conditional, plain]).float()
    if not torch.isfinite(result).all():
        raise ValueError("Invalid row correction")
    return result


def margins(logits):
    import torch

    return logits[:, TOKEN] - torch.maximum(
        logits[:, :TOKEN].amax(1), logits[:, TOKEN + 1 :].amax(1)
    )


def score(logits, labels, groups):
    import torch

    top = logits.argmax(1)
    data = torch.stack([top == TOKEN, top == labels], 1).tolist()
    counts = {
        "start": 0,
        "ct": 0,
        "name": 0,
        "stop": 0,
        "suffix": 0,
        "whole": 0,
        "given": 0,
        "after": 0,
    }
    pos = 0
    for kind, n in groups:
        part = data[pos : pos + n]
        pos += n
        if kind != "ask":
            counts[kind] += int(part[0][0])
            continue
        hit = [q[1] for q in part]
        counts["start"] += hit[0]
        counts["ct"] += hit[1]
        counts["name"] += all(hit[2:-1])
        counts["stop"] += hit[-1]
        counts["suffix"] += all(hit[1:])
        counts["whole"] += all(hit)
    if pos != len(data):
        raise ValueError("Incomplete command positions")
    return counts


def verify_change(old, new, offset, patch):
    """Check the complete file, including padding and metadata."""
    with old.open("rb") as a, new.open("rb") as z:
        remaining = offset
        while remaining:
            block = a.read(min(remaining, 8 << 20))
            if not block or z.read(len(block)) != block:
                raise ValueError("Changed bytes before tied row")
            remaining -= len(block)
        if a.read(len(patch)) == patch or z.read(len(patch)) != patch:
            raise ValueError("Wrong row edit")
        while block := a.read(8 << 20):
            if z.read(len(block)) != block:
                raise ValueError("Changed bytes after tied row")
        if z.read(1):
            raise ValueError("File grew")


def export(g, source, k, value):
    import torch

    original = e.rev.student_file(source)
    file = path(k)
    tmp = file.with_suffix(".part")
    table = b.f.o.table(g.GGUFReader(str(original)))[TABLE]
    row = table.data.reshape(131072, -1)
    if table.tensor_type != g.GGMLQuantizationType.Q6_K or row.shape[1] != 2520:
        raise ValueError("Expected Q6_K tied table")
    pos = int(table.data_offset) + TOKEN * row.shape[1]
    patch = b.f.pack(value[None].contiguous().cpu().numpy(), kind=14).tobytes()
    if len(patch) != row.shape[1]:
        raise ValueError("Incorrect compressed row size")
    shutil.copyfile(original, tmp)
    with tmp.open("r+b") as f:
        f.seek(pos)
        f.write(patch)
    verify_change(original, tmp, pos, patch)
    stored = b.f.o.table(g.GGUFReader(str(tmp)))[TABLE]
    reloaded = stored.data.reshape(131072, -1)[TOKEN : TOKEN + 1]
    if reloaded.tobytes() != patch:
        raise ValueError("Failed to reload command row")
    x = g.dequantize(reloaded, stored.tensor_type)
    tmp.replace(file)
    return torch.from_numpy(x[0]).to(device=value.device, dtype=torch.bfloat16)


@contextmanager
def tied_change(weight, index, replacement):
    original = weight[index].clone()
    try:
        weight[index].copy_(replacement)
        yield
    finally:
        weight[index].copy_(original)


def trial(engine, g, source):
    import torch

    head = engine.model.lm_head
    if (
        head.weight is not base.core.backbone_of(engine).embed_tokens.weight
        or head.bias is not None
    ):
        raise ValueError("Non-tied vocabulary")
    train = encode(engine.tok, examples(True))
    test = encode(engine.tok, examples(False))
    features, labels, _ = capture(engine, train)
    pos = labels == TOKEN
    if int(pos.sum()) != 47:
        raise ValueError("Unrecognized teacher commands")
    target = (MARGIN - margins(head(features[pos]).float())).clamp_min(0)
    updates = directions(features, pos, target)
    print("Fitted", source, int(pos.sum()), len(labels), flush=True)
    x, y, groups = capture(engine, test)
    raw = head(x).float()
    data = {"before": score(raw, y, groups), "files": {}}
    for k, delta in zip(FAMILIES[source], updates, strict=True):
        initial = head.weight[TOKEN].float()
        row = export(g, source, k, initial + delta)
        fixed = raw.clone()
        with tied_change(head.weight, TOKEN, row):
            fixed[:, TOKEN] = head(x).float()[:, TOKEN]
            actual = head(capture(engine, test)[0]).float()
        if not torch.equal(raw, head(capture(engine, test)[0]).float()):
            raise ValueError("Command rollback changed logits")
        data["files"][k] = {
            "sha256": checksum(path(k)),
            "output": score(fixed, y, groups),
            "physical": score(actual, y, groups),
            "norm": float((row.float() - initial).norm()),
            "mean_gain": float(features[pos].float().mean(0) @ delta),
            "disagree": int((fixed.argmax(1) != actual.argmax(1)).sum()),
            "positions": len(y),
        }
        print("Verified", k, data["files"][k]["physical"], flush=True)
    return data


def validate(source):
    result = read(marker(source))
    data = result["data"]
    if (
        result["spec"] != spec(source)
        or result["digest"] != digest(data)
        or data["files"].keys() != FAMILIES[source].keys()
        or any(
            path(k).stat().st_size != result["spec"]["bytes"] for k in FAMILIES[source]
        )
    ):
        raise ValueError("Changed command study")
    return data


def checked(k):
    source = next(s for s, d in FAMILIES.items() if k in d)
    return validate(source)["files"][k]


def run(source):
    import torch

    cfg = spec(source)
    engine, fp = base.load_checked(b.o.t.SOURCE)
    if fp != b.spec()["source"]:
        raise ValueError("Changed original")
    g = base.tensors.library()
    native = host_snapshot(engine.model)
    initial = base.core.remember(engine)
    with torch.inference_mode():
        try:
            base.parent(engine, base.decode(g, b.o.path(LEAD), b.spec()["parent"]))
            if source == SMALL:
                ids = base.coordinates(read(b.DONE)["records"], source, "cuda")
                small = base.condensed(
                    engine, base.decode(g, b.path(source), cfg["parent"]), ids
                )
                base.core.restore(engine, small)
            before = fingerprint(engine.model)
            data = trial(engine, g, source)
            if fingerprint(engine.model) != before:
                raise ValueError("Study changed source model")
        finally:
            base.core.restore(engine, initial)
            for name, w in engine.model.named_parameters():
                w.copy_(native[name])
        if fingerprint(engine.model) != fp:
            raise ValueError("Native checkpoint not restored")
    if checksum(e.rev.student_file(source)) != cfg["parent"]:
        raise ValueError("File changed during trial")
    write(marker(source), {"spec": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for source, files in FAMILIES.items():
        yield Work(
            "command-fit-" + source,
            marker(source),
            ("./torch-run", "command_row.py", source),
            (b.DONE, e.marker("teacher", "deliberating"), h.SNAPSHOT),
        )
        for k in files:
            for study, panel in (("records", h), ("rules", rules)):
                yield Work(
                    k + "-" + study + "-direct",
                    panel.marker(k, "direct"),
                    (
                        "flock",
                        ".local/gpu.lock",
                        ".local/research-tools/bin/python",
                        "-u",
                        "memory_watch.py",
                        "block_trial.py",
                        k,
                        study,
                        "direct",
                    ),
                    (
                        marker(source),
                        panel.marker(source, "direct"),
                        panel.marker("teacher", "direct"),
                    ),
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=FAMILIES)
    source = parser.parse_args().source
    if not marker(source).exists():
        run(source)
    validate(source)
