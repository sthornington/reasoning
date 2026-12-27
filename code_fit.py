"""Choose three-bit codes that conserve how a deployed projection responds to changes."""

import hashlib
import math
import random
import shutil

import bit_map as change
import bit_tensors as tensors
import condition_study as evidence
import residual_probe as probe
import trained_order as trained
from binding_portable import checksum
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from transfer import encode
from width_study import read

F = trained.f
BASE = trained.BASE / "codes"
DONE = BASE / "verified.json"
ARMS = {
    "ordinary": "Output fit",
    "paired": "Changed input",
    "shuffled": "Unrelated pairs",
}
KEYS = {"codes-" + k: k for k in ARMS}
GROUPS = ("routes", "evidence", "work")
SEED = 9743512
ROUNDS = 6
RANGE = F.WIDTH
SPLITS = ("fit", "replicate")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown correction")
    return trained.FOLDER / ("codes-" + arm + ".gguf")


def cases(split):
    import route_revision as rev
    from rolling_tasks import KINDS, panel

    seed = SEED + SPLITS.index(split)
    rng = random.Random(seed)
    routes = [
        {"system": rev.r.DIRECT, "user": q.prompt, "gold": q.gold}
        for i in range(8)
        for q in rev.family(f"codes-{seed}-{i}", rng, (2, 3 + i % 4, 6))
    ]
    # Change a requested period while preserving the actual record, readings and budget.
    reports = evidence.panel(split)[:96]
    records = [
        q.training()
        for i in range(0, len(reports), 4)
        for j in (0, 1)
        for q in (reports[i + j], reports[i + j + 2])
    ]
    work = panel(seed, "eval", dict.fromkeys(KINDS, 4))
    work = [q for k in KINDS for q in [p for p in work if p.domain == k][:8]]
    if [len(x) for x in (routes, records, work)] != [96, 96, 32] or any(
        a.uid[:-1] != b.uid[:-1] or a.answer == b.answer
        for a, b in zip(work[::2], work[1::2], strict=True)
    ):
        raise ValueError("Unpaired reasoning")
    return routes, records, work


def spec():
    parent = trained.checked("energy")
    rows = [cases(k) for k in SPLITS]
    texts = [x["user"] for group in rows for part in group[:2] for x in part] + [
        x.prompt for group in rows for x in group[2]
    ]
    if len(texts) != len(set(texts)):
        raise ValueError("Calibration and replication overlap")
    return {
        **{k: parent[k] for k in ("source", "parameters", "base", "bytes", "lineage")},
        "sorted": parent["sha256"],
        "prompts": digest(rows),
        "seed": SEED,
        "rounds": ROUNDS,
        "version": 1,
    }


def batches(engine, split):
    import torch

    routes, records, work = cases(split)
    for name, part in zip(GROUPS[:2], (routes, records), strict=True):
        for i in range(0, len(part), 12):
            ids = [encode(engine.tok, x)[0] for x in part[i : i + 12]]
            width = max(map(len, ids))
            tokens = torch.tensor(
                [x + [engine.tok.pad_token_id] * (width - len(x)) for x in ids],
                device="cuda",
            )
            ends = torch.tensor([len(x) - 1 for x in ids], device="cuda").view(-1, 1)
            yield name, tokens, ends
    for qs, ps in probe.p.w.generate(engine, split, items=work, limit=48):
        for i in range(0, len(qs), 8):
            ids, ends = probe.p.encode(
                qs[i : i + 8], ps[i : i + 8], engine.tok.pad_token_id, "cuda"
            )
            yield "work", ids, ends[:, [4, 12]]


def visit(engine, batch, capture=False):
    import torch

    rows = {k: [] for k in GROUPS}
    states = [{k: [] for k in GROUPS} for _ in range(F.N)]
    calls = []

    def select(x):
        # work: each prefix is used on both questions at every offset
        return (
            x[torch.arange(len(ends), device=x.device)[:, None], ends]
            .transpose(0, 1)
            .flatten(0, 1)
        )

    def save(i):
        def capture_input(module, args):
            states[i][kind].append(select(args[0]).clone())

        return capture_input

    try:
        if capture:
            for i, layer in enumerate(layers_of(engine)):
                calls.append(layer.mlp.down_proj.register_forward_pre_hook(save(i)))
        for kind, ids, ends in batch:
            hidden = backbone_of(engine)(
                input_ids=ids, use_cache=False
            ).last_hidden_state
            logits = engine.model.lm_head(select(hidden)).float()
            rows[kind].append(logits)
    finally:
        for h in calls:
            h.remove()
    result = {k: torch.cat(v) for k, v in rows.items()}
    if [len(result[k]) for k in GROUPS] != [96, 96, 128]:
        raise ValueError("Missing paired states")
    return result, (
        [{k: torch.cat(v) for k, v in x.items()} for x in states] if capture else None
    )


def design(x, arm):
    import torch

    data = []
    for k in GROUPS:
        a = x[k].float()
        if len(a) % 2 or len(a) < 4:
            raise ValueError("Invalid pairs")
        common = a / a.norm()
        if arm == "ordinary":
            data.append(common)
        else:
            if arm not in ("paired", "shuffled"):
                raise ValueError("Unknown objective")
            second = a[1::2]
            if arm == "shuffled":
                # In work, adjacent pair numbers share a question pair. Offset by half a batch.
                second = second.roll(len(second) // 2 if k != "work" else 4, dims=0)
            diff = a[::2] - second
            data.extend((common, diff / diff.norm()))
    result = torch.cat(data)
    if not torch.isfinite(result).all():
        raise ValueError("Degenerate activity")
    return result.contiguous()


def unpack(raw):
    """Return signed Q3_K levels and per-coordinate steps."""
    import torch

    b = raw.reshape(-1, 110)
    levels = (
        b[:, 32:96].view(-1, 2, 1, 32)
        >> (2 * torch.arange(4, device=b.device, dtype=b.dtype)).view(1, 1, 4, 1)
    ) & 3
    high = (
        b[:, :32].view(-1, 1, 32)
        >> torch.arange(8, device=b.device, dtype=b.dtype).view(1, 8, 1)
    ) & 1
    signed = levels.reshape(-1, 256).to(torch.int8) + 4 * (
        high.reshape(-1, 256).to(torch.int8) - 1
    )
    low = torch.cat((b[:, 96:104] & 15, b[:, 96:104] >> 4), 1)
    upper = torch.cat([(b[:, 104:108] >> i) & 3 for i in (0, 2, 4, 6)], 1)
    scale = (low.float() + 16 * upper.float() - 32) * b[:, 108:110].contiguous().view(
        torch.float16
    ).float()
    return signed.view(len(raw), -1), scale.repeat_interleave(16, dim=1).view(
        len(raw), -1
    )


def repack(raw, levels):
    import torch

    out = raw.clone()
    b = out.view(-1, 110)
    signed = levels.reshape(-1, 8, 32)
    if levels.min() < -4 or levels.max() > 3:
        raise ValueError("Out-of-range code")
    b[:, :32] = sum((signed[:, j] >= 0).to(torch.uint8) << j for j in range(8))
    b[:, 32:96] = sum(
        ((signed[:, j::4] & 3).to(torch.uint8) << (2 * j)) for j in range(4)
    ).reshape(-1, 64)
    return out


def optimize(target, start, step, x, width, rounds=ROUNDS):
    """One proposed one-level change per group, full row loss acceptance."""
    import torch

    if width > target.size(1) or target.size(1) % 256 or x.size(1) != target.size(1):
        raise ValueError("Invalid grouped projection")
    codes = start.clone()
    diag = x.square().sum(0)
    residual = (step * codes - target) @ x.T
    error = residual.square().sum(1)
    before = float(error.sum())
    for _ in range(rounds):
        grad = (residual @ x) * step
        shift = torch.where(grad > 0, -1, 1).to(torch.int8)
        proposed = codes + shift
        gain = 2 * grad.abs() - diag * step.square()
        gain.masked_fill_((proposed > 3) | (proposed < -4), -torch.inf)
        gain[:, width:] = -torch.inf
        value, index = gain.view(len(codes), -1, 256).max(2)
        delta = torch.zeros_like(codes)
        delta.view(len(codes), -1, 256).scatter_(
            2, index[:, :, None], (value > 0).to(torch.int8)[:, :, None]
        )
        proposed = codes + shift * delta
        test = (step * proposed - target) @ x.T
        loss = test.square().sum(1)
        ok = loss < error
        codes = torch.where(ok[:, None], proposed, codes)
        error = torch.where(ok, loss, error)
        residual = torch.where(ok[:, None], test, residual)
    if (
        not math.isfinite(before)
        or not 0 <= float(error.sum()) <= before
        or not torch.equal(codes[:, width:], start[:, width:])
    ):
        raise ValueError("Failed row update")
    return codes, [before, float(error.sum()), int((codes != start).sum())]


def group_order(i, src, book, ids, g):
    import numpy as np
    import torch

    gram_path = F.GRAMS / f"{i}.pt"
    if checksum(gram_path) != F.verified("pad")["layers"][i]["calibration"]:
        raise ValueError("Changed channel calibration")
    gram = torch.load(gram_path, mmap=True, weights_only=True).numpy()
    idx = trained.orders(gram.diagonal()[ids], i)["energy"]
    if (
        hashlib.sha256(idx.tobytes()).hexdigest()
        != trained.checked("energy")["layers"][i]["order"]
    ):
        raise ValueError("Different channel order")
    gate, up, down = F.o.names(i)
    for k in (gate, up):
        if not np.array_equal(
            src[k].data.reshape(RANGE, -1)[idx], book[k].data.reshape(F.PAD, -1)[:RANGE]
        ):
            raise ValueError("Sorted upstream mismatch")
    if book[down].tensor_type != g.GGMLQuantizationType.Q3_K:
        raise ValueError("Invalid output format")
    return torch.as_tensor(idx, device="cuda")


def edit(i, src, book, ids, g, activations, streams):
    import numpy as np
    import torch

    idx = group_order(i, src, book, ids, g)
    down = F.o.names(i)[2]
    q = book[down]
    old = src[down]
    source = torch.from_numpy(
        g.dequantize(old.data.reshape(F.HIDDEN, -1), old.tensor_type)
    ).cuda()
    target = torch.nn.functional.pad(source[:, idx], (0, F.EXTRA))
    raw = torch.from_numpy(q.data.reshape(F.HIDDEN, -1).copy()).cuda()
    levels, step = unpack(raw)
    decoded = g.dequantize(q.data.reshape(F.HIDDEN, -1), q.tensor_type)
    if not (
        torch.equal(raw, repack(raw, levels))
        and np.array_equal((levels * step).cpu().numpy(), decoded)
    ) or np.any(decoded[:, RANGE:]):
        raise ValueError("Unverified code layout")
    logs = {}
    for arm in ARMS:
        design_x = design(activations, arm)
        x = torch.nn.functional.pad(design_x[:, idx], (0, F.EXTRA))
        codes, metrics = optimize(target, levels, step, x, RANGE)
        edited = repack(raw, codes)
        output = edited.cpu().numpy()
        if not np.array_equal(
            g.dequantize(output, q.tensor_type), (codes * step).cpu().numpy()
        ):
            raise ValueError("Native decoder disagrees")
        out = streams[arm]
        out.seek(q.data_offset)
        if out.write(memoryview(output).cast("B")) != q.n_bytes:
            raise ValueError("Short write")
        logs[arm] = {
            "metrics": metrics,
            "key": down,
            "bytes": hashlib.sha256(output).hexdigest(),
        }
    return logs, idx.argsort()


def compare(pred, ref):
    result = {}
    for k in GROUPS:
        delta = pred[k].softmax(-1) - ref[k].softmax(-1)
        tv = delta.abs().sum(1) * 0.5
        contrast = (delta[::2] - delta[1::2]).abs().sum(1) * 0.25
        result[k] = [
            tv.view(-1, 2).mean(1).tolist(),
            contrast.tolist(),
            int((pred[k].argmax(1) == ref[k].argmax(1)).sum()),
        ]
    return result


def measure(engine, book, old, inv, logs, hold, reference):
    import numpy as np
    import torch

    donors = []
    keys = [F.o.names(i)[2] for i in range(F.N)]
    for k in book:
        if k not in keys and not np.array_equal(book[k].data, old[k].data):
            raise ValueError("Unexpected change outside projections")
    for i, k in enumerate(keys):
        raw = book[k].data
        if logs and (
            logs[i]["key"] != k or hashlib.sha256(raw).hexdigest() != logs[i]["bytes"]
        ):
            raise ValueError("Reload mismatch")
        if not np.array_equal(
            raw.reshape(-1, 110)[:, 96:], old[k].data.reshape(-1, 110)[:, 96:]
        ):
            raise ValueError("Changed scales")
        decoded = tensors.decode(book[k], "cuda")
        if torch.count_nonzero(decoded[:, RANGE:]):
            raise ValueError("Padding changed")
        donors.append(decoded.index_select(1, inv[i]))
    with change.replace(engine, donors, range(F.N)):
        intervention = visit(engine, hold)[0]
    with change.replace(engine, donors, range(F.N), actual=True):
        actual = visit(engine, hold)[0]
    rollback = visit(engine, hold)[0]
    if not all(
        torch.equal(intervention[k], actual[k])
        and torch.equal(rollback[k], reference[k])
        for k in GROUPS
    ):
        raise ValueError("Activation replacement or rollback differs")
    return compare(actual, reference)


def checked(arm):
    record = read(DONE)
    meta = read(path(arm).with_suffix(".json"))
    if (
        record["config"] != spec()
        or meta
        != {
            **record["config"],
            "format": path(arm).stem,
            "sha256": record["files"][arm],
        }
        or path(arm).stat().st_size != meta["bytes"]
        or record["digest"] != digest((record["layers"], record["scores"]))
    ):
        raise ValueError("Changed code edit")
    validate_layers(record["layers"][arm], trained.checked("energy")["layers"])
    return meta


def validate_layers(rows, base):
    if len(rows) != F.N or len(base) != F.N:
        raise ValueError("Missing layers")
    changed = 0
    for i, (row, original) in enumerate(zip(rows, base, strict=True)):
        x, y, n = row["metrics"]
        same = row["bytes"] == original["tensors"][-1]
        if (
            row["key"] != F.o.names(i)[2]
            or not 0 <= y <= x < math.inf
            or not x > 0
            or not isinstance(n, int)
            or not 0 <= n <= F.HIDDEN * 33 * ROUNDS
            or (n == 0) != same
            or (x == y) != same
        ):
            raise ValueError("Inconsistent code update")
        changed += n
    if not changed:
        raise ValueError("No weights changed")


def execute():
    from contextlib import ExitStack

    import torch

    cfg = spec()
    g = tensors.library()
    src = probe.load_book(g, trained.ORIGINAL, cfg["base"])
    original = trained.path("energy")
    sorted_book = probe.load_book(g, original, cfg["sorted"])
    engine, identity = load_checked(trained.SOURCE)
    if identity != cfg["source"]:
        raise ValueError("Unmatched source")
    native = host_snapshot(engine.model)
    ids = torch.load(F.LINEAGE, weights_only=True).numpy()
    temporary = {a: path(a).with_suffix(".partial") for a in ARMS}
    logs = {a: [] for a in ARMS}
    scores = {}
    hashes = {}
    with torch.inference_mode():
        try:
            params = dict(engine.model.named_parameters())
            if set(params) != set(tensors.native_names().values()):
                raise ValueError("Invalid parameter inventory")
            for k, name in tensors.native_names().items():
                params[name].copy_(
                    tensors.decode(src[k], "cuda").reshape_as(params[name])
                )
            anchor = fingerprint(engine.model)
            print("Verified trained Q4", flush=True)
            _, acts = visit(engine, list(batches(engine, "fit")), True)
            hold = list(batches(engine, "replicate"))
            reference = visit(engine, hold)[0]
            inverse = []
            with ExitStack() as stack:
                handles = {}
                for arm, tmp in temporary.items():
                    shutil.copyfile(original, tmp)
                    handles[arm] = stack.enter_context(tmp.open("r+b"))
                for i in range(F.N):
                    results, idx = edit(
                        i, src, sorted_book, ids[i], g, acts[i], handles
                    )
                    inverse.append(idx)
                    for arm, row in results.items():
                        logs[arm].append(row)
                    print("Verified projection", i + 1, "of", F.N, flush=True)
            del acts
            scores["sorted"] = measure(
                engine, sorted_book, sorted_book, inverse, None, hold, reference
            )
            for arm, tmp in temporary.items():
                hashes[arm] = checksum(tmp)
                new = probe.load_book(g, tmp, hashes[arm])
                scores[arm] = measure(
                    engine, new, sorted_book, inverse, logs[arm], hold, reference
                )
                if fingerprint(engine.model) != anchor:
                    raise ValueError("Q4 rollback failed")
                print("Verified responses", arm, flush=True)
        finally:
            for k, w in engine.model.named_parameters():
                w.copy_(native[k])
        if fingerprint(engine.model) != identity:
            raise ValueError("Native rollback failed")
    if (
        len(set(hashes.values())) != 3
        or checksum(original) != cfg["sorted"]
        or checksum(trained.ORIGINAL) != cfg["base"]
    ):
        raise ValueError("Duplicate or changed source")
    for arm in ARMS:
        validate_layers(logs[arm], trained.checked("energy")["layers"])
    for arm, tmp in temporary.items():
        if tmp.stat().st_size != cfg["bytes"] or (
            path(arm).exists() and checksum(path(arm)) != hashes[arm]
        ):
            raise ValueError("Different file size or identity")
        tmp.replace(path(arm))
        write(
            path(arm).with_suffix(".json"),
            {**cfg, "format": path(arm).stem, "sha256": hashes[arm]},
        )
    write(
        DONE,
        {
            "config": cfg,
            "files": hashes,
            "layers": logs,
            "scores": scores,
            "digest": digest((logs, scores)),
        },
    )
    for arm in ARMS:
        checked(arm)


def job():
    from campaign import Work

    return Work("code-fit", DONE, ("./torch-run", "code_fit.py"), (trained.DONE,))


if __name__ == "__main__":
    if not DONE.is_file():
        execute()
    else:
        for a in ARMS:
            if checksum(path(a)) != checked(a)["sha256"]:
                raise ValueError("File mismatch")
