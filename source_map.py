"""Allocate down-projection precision by a causal test of requesting missing evidence."""

import hashlib
import math
import random
import struct
from statistics import mean

import bit_map as m
import code_fit as c
import evidence_choice as e
import source_precision as p
from binding_portable import checksum
from core_fit import backbone_of
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

N = p.f.N
SEED = 7118563
DONE = p.BASE / "routing.json"
ARMS = {
    "action": "Source choice",
    "error": "Projection error",
    "random": "Random locations",
}
KEYS = {"routing-" + k: k for k in ARMS}
ORDER = ("high", "low")
LIMITS = (3, 4)
BYTES_DELTA = p.BYTES * sum(
    count * (p.ENC[k][1] - p.f.BLOCK_BYTES)
    for count, k in zip(LIMITS, ORDER, strict=True)
)
SPLITS = {"select": (0, 6.5), "replicate": (1, 7.5)}
WEB = (1488, 116082)
ANSWER = (57445, 51935, 14089, 16071)


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected allocation")
    return p.t.FOLDER / ("routing-" + arm + ".gguf")


def paired(split):
    fold, cutoff = SPLITS[split]
    catalog = read(e.SNAPSHOT)
    return [
        e.prompt({**q, "need": need}, [], catalog)
        for i, q in enumerate(e.task.cases(cutoff))
        if (i // 2) % 2 == fold
        for need in ("web", "read")
    ]


def spec():
    cfg = p.checked()
    parent = p.t.checked("energy")
    items = [paired(k) for k in SPLITS]
    if len(set(items[0] + items[1])) != 48:
        raise ValueError("Non-independent prompts")
    return {
        "source": parent["source"],
        "sorted": parent["sha256"],
        "encodings": digest(cfg),
        "inputs": digest(items),
        "sources": e.signature(read(e.SNAPSHOT)),
        "parameters": parent["parameters"],
        "bytes": parent["bytes"] + BYTES_DELTA,
        "seed": SEED,
        "version": 1,
    }


def allocate(effects, counts=LIMITS):
    """Optimize the additive proxy subject to disjoint upgrade and downgrade counts."""
    a, b = (effects[k] for k in ORDER)
    if (
        len(a) != len(b)
        or not all(math.isfinite(x) for x in [*a, *b])
        or min(counts) < 0
        or sum(counts) > len(a)
    ):
        raise ValueError("Invalid assignment")
    table = {(0, 0): (0.0, [], [])}
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        nxt = table.copy()
        for (h, l), (score, hi, lo) in table.items():
            for state, candidate in [
                ((h + 1, l), (score + x, [*hi, i], lo)),
                ((h, l + 1), (score + y, hi, [*lo, i])),
            ]:
                if (
                    state[0] <= counts[0]
                    and state[1] <= counts[1]
                    and (state not in nxt or candidate[0] > nxt[state][0])
                ):
                    nxt[state] = candidate
        table = nxt
    _, hi, lo = table[counts]
    return {"high": hi, "low": lo}


def select(effects):
    old = p.t.checked("energy")["layers"]
    alternatives = p.checked()["files"]
    local = {
        k: [a["error"] - b[k]["error"] for a, b in zip(old, alternatives, strict=True)]
        for k in ORDER
    }
    ids = random.Random(SEED).sample(range(N), sum(LIMITS))
    return {
        "action": allocate(effects),
        "error": allocate(local),
        "random": {"high": sorted(ids[: LIMITS[0]]), "low": sorted(ids[LIMITS[0] :])},
    }


def prepare(tok, panel=paired):
    import torch

    ids = {
        s: tuple(tok.encode(w + s, add_special_tokens=False)[0] for w in (" ", ""))
        for s in ("WEB", "YES", "NO")
    }
    if ids["WEB"] != WEB or ids["YES"] + ids["NO"] != ANSWER:
        raise ValueError("Changed command tokens")
    data = {}
    for k in SPLITS:
        encoded = e.pr.tokenize(tok, panel(k))["direct"]
        size = max(map(len, encoded))
        mat = torch.tensor(
            [x + [tok.pad_token_id] * (size - len(x)) for x in encoded], device="cuda"
        )
        ends = torch.tensor([len(x) - 1 for x in encoded], device="cuda")
        data[k] = (mat, ends)
    return data


def last(engine, batch):
    import torch

    ids, ends = batch
    h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
    return engine.model.lm_head(
        h[torch.arange(len(ids), device=ids.device), ends]
    ).float()


def scores(logits):
    import torch

    a = logits[:, WEB].logsumexp(1)
    b = logits[:, ANSWER].logsumexp(1)
    margin = (a - b).view(-1, 2)
    logp = torch.nn.functional.logsigmoid(margin * margin.new_tensor([1, -1])).mean(1)
    choice = logits.argmax(1).view(-1, 2)
    lookup = torch.isin(choice[:, 0], choice.new_tensor(WEB))
    answer = torch.isin(choice[:, 1], choice.new_tensor(ANSWER))
    return {
        "score": logp.tolist(),
        "margins": margin.tolist(),
        "lookup": int(lookup.sum()),
        "answer": int(answer.sum()),
        "joint": int((lookup & answer).sum()),
    }


def choices(plan):
    used = {}
    for k, count in zip(ORDER, LIMITS, strict=True):
        if len(plan[k]) != count:
            raise ValueError("Wrong precision count")
        for i in plan[k]:
            if i not in range(N) or i in used:
                raise ValueError("Overlapping assignment")
            used[i] = k
    return used


def raw(k, i, record):
    import numpy as np

    value = np.fromfile(p.path(k, i), dtype=np.uint8)
    if hashlib.sha256(value).hexdigest() != record[i][k]["sha"]:
        raise ValueError("Incorrect quantization input")
    return value.reshape(p.f.HIDDEN, -1)


def export(g, reader, arm, plan, record):
    import numpy as np

    sites = {p.f.o.names(i)[2]: (i, k) for i, k in choices(plan).items()}
    header = bytearray(reader.data[: reader.data_offset])
    entries = []
    cursor = 0
    for t in reader.tensors:
        flag = int(t.tensor_type)
        pos = t.field.offset + sum(x.nbytes for x in t.field.parts[:4])
        if struct.unpack_from("<IQ", header, pos) != (
            flag,
            t.data_offset - reader.data_offset,
        ):
            raise ValueError("Different GGUF header")
        data = t.data
        if t.name in sites:
            if flag != p.f.Q3 or t.n_bytes != p.BYTES * p.f.BLOCK_BYTES:
                raise ValueError("Different down layout")
            i, k = sites[t.name]
            flag = p.ENC[k][0]
            data = raw(k, i, record)
        if data.nbytes % reader.alignment:
            raise ValueError("Unaligned output")
        struct.pack_into("<IQ", header, pos, flag, cursor)
        entries.append((t.name, t.shape, flag, data))
        cursor += data.nbytes
    tmp = path(arm).with_suffix(".partial")
    with tmp.open("wb") as out:
        out.write(header)
        for _, _, _, data in entries:
            if out.write(memoryview(data).cast("B")) != data.nbytes:
                raise ValueError("Short write")
    check = g.GGUFReader(str(tmp))
    if (
        bytes(check.data[: check.data_offset]) != header
        or tmp.stat().st_size != spec()["bytes"]
    ):
        raise ValueError("Invalid exported size")
    for item, (name, shape, flag, data) in zip(check.tensors, entries, strict=True):
        if (
            item.name != name
            or not np.array_equal(item.shape, shape)
            or int(item.tensor_type) != flag
            or not np.array_equal(data.ravel(), item.data.ravel())
        ):
            raise ValueError("Reopened model differs")
    sha = checksum(tmp)
    if path(arm).exists() and checksum(path(arm)) != sha:
        raise ValueError("Mismatched rerun")
    tmp.replace(path(arm))
    write(
        path(arm).with_suffix(".json"),
        {**spec(), "format": path(arm).stem, "allocation": plan, "sha256": sha},
    )
    return sha


def sets(g, src, book, record):
    import torch

    ids = torch.load(p.f.LINEAGE, weights_only=True).numpy()
    out = {k: [] for k in ("sorted", *ORDER)}
    for i in range(N):
        idx = c.group_order(i, src, book, ids[i], g).argsort()
        out["sorted"].append(
            c.tensors.decode(book[p.f.o.names(i)[2]], "cuda").index_select(1, idx)
        )
        for k in ORDER:
            data = raw(k, i, record)
            f = g.GGMLQuantizationType(p.ENC[k][0])
            w = torch.from_numpy(g.dequantize(data, f)).to(
                device="cuda", dtype=torch.bfloat16
            )
            if torch.count_nonzero(w[:, p.f.WIDTH :]):
                raise ValueError("Active spare channels")
            out[k].append(w.index_select(1, idx))
    return out


def sweep(engine, batches, weights):
    import torch

    results = {"parent": {s: scores(last(engine, b)) for s, b in batches.items()}}
    single = {}
    with m.replace(engine, weights["sorted"], range(N), actual=True):
        before = {s: last(engine, b) for s, b in batches.items()}
        results["sorted"] = {s: scores(x) for s, x in before.items()}
        for k in ORDER:
            single[k] = []
            for i in range(N):
                with m.replace(engine, weights[k], [i]):
                    single[k].append(scores(last(engine, batches["select"])))
            print("Verified one-layer sweep", k, flush=True)
        base = mean(results["sorted"]["select"]["score"])
        effects = {k: [mean(x["score"]) - base for x in single[k]] for k in ORDER}
        plans = select(effects)
        for arm, plan in plans.items():
            selected = choices(plan)
            candidate = [weights[selected.get(i, "sorted")][i] for i in range(N)]
            with m.replace(engine, candidate, selected):
                active = {s: last(engine, b) for s, b in batches.items()}
            with m.replace(engine, candidate, selected, actual=True):
                physical = {s: last(engine, b) for s, b in batches.items()}
            if any(
                not torch.equal(physical[s], active[s])
                or not torch.equal(before[s], last(engine, batches[s]))
                for s in SPLITS
            ):
                raise ValueError("Inconsistent intervention or rollback")
            results[arm] = {s: scores(x) for s, x in physical.items()}
            print("Verified activation and weight edit", arm, flush=True)
    return {"singles": single, "effects": effects, "plans": plans, "scores": results}


def verified():
    data = read(DONE)
    if (
        data["config"] != spec()
        or digest(data["measurements"]) != data["digest"]
        or set(data["files"]) != set(ARMS)
        or data["measurements"]["plans"] != select(data["measurements"]["effects"])
    ):
        raise ValueError("Unmatched response study")
    return data


def checked(arm):
    data = verified()
    info = read(path(arm).with_suffix(".json"))
    if (
        info
        != {
            **data["config"],
            "format": path(arm).stem,
            "allocation": data["measurements"]["plans"][arm],
            "sha256": data["files"][arm],
        }
        or path(arm).stat().st_size != info["bytes"]
    ):
        raise ValueError("Incorrect response file")
    return info


def run():
    import torch

    cfg = spec()
    record = p.checked()["files"]
    g = c.tensors.library()
    src = c.probe.load_book(g, p.t.ORIGINAL, p.t.checked("energy")["base"])
    if checksum(p.t.path("energy")) != cfg["sorted"]:
        raise ValueError("Wrong sorted file")
    reader = g.GGUFReader(str(p.t.path("energy")))
    book = p.f.o.table(reader)
    engine, fp = load_checked(p.t.SOURCE)
    if fp != cfg["source"]:
        raise ValueError("Wrong parent weights")
    batches = prepare(engine.tok)
    native = host_snapshot(engine.model)
    with torch.inference_mode():
        try:
            params = dict(engine.model.named_parameters())
            if set(params) != set(c.tensors.native_names().values()):
                raise ValueError("Unexpected native model")
            for k, name in c.tensors.native_names().items():
                params[name].copy_(
                    c.tensors.decode(src[k], "cuda").reshape_as(params[name])
                )
            q4 = fingerprint(engine.model)
            weights = sets(g, src, book, record)
            print("Verified deployment reconstructions", flush=True)
            outcome = sweep(engine, batches, weights)
            if fingerprint(engine.model) != q4:
                raise ValueError("Q4 rollback failed")
        finally:
            for k, w in engine.model.named_parameters():
                w.copy_(native[k])
        if fingerprint(engine.model) != fp:
            raise ValueError("Native rollback failed")
    files = {k: export(g, reader, k, outcome["plans"][k], record) for k in ARMS}
    if (
        checksum(p.t.path("energy")) != cfg["sorted"]
        or checksum(p.t.ORIGINAL) != p.t.checked("energy")["base"]
    ):
        raise ValueError("Changed reference")
    write(
        DONE,
        {
            "config": cfg,
            "files": files,
            "measurements": outcome,
            "digest": digest(outcome),
        },
    )
    verified()


def jobs():
    from campaign import Work

    yield Work("routing-precision", p.DONE, ("./run-source-precision",), (p.t.DONE,))
    yield Work(
        "routing-map",
        DONE,
        ("./torch-run", "source_map.py"),
        (
            e.SNAPSHOT,
            p.DONE,
            e.marker(e.TRAINED, "direct"),
            e.marker(e.SORTED, "direct"),
        ),
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    for arm in ARMS:
        if checksum(path(arm)) != checked(arm)["sha256"]:
            raise ValueError("File verification failed")
