"""Check a physical reduction against causal interventions on the organized parent."""

from contextlib import contextmanager
from statistics import mean

import bit_tensors as tensors
import block_cut as b
import core_fit as core
import matched_positions as match
import source_map as s
from binding_portable import checksum
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

DONE = b.BASE / "causal.json"
SEED = 887331
PARENT = "organized"


def questions():
    qs = match.make_cases(SEED, 4, "packed")
    return {k: qs[36 * j : 36 * (j + 1)] for j, k in enumerate(s.SPLITS)}


def spec():
    return {
        "base": b.spec()["parent"],
        "files": {k: b.checked(k)["sha256"] for k in b.KEYS},
        "plans": digest(read(b.DONE)["records"]),
        "routes": digest(questions()),
        "sources": digest([s.paired(k) for k in s.SPLITS]),
        "version": 1,
    }


def coordinates(records, k, device):
    import torch

    return [
        torch.tensor(
            [x for x in range(b.f.WIDTH) if x // b.BLOCK not in row[k]["drop"]],
            dtype=torch.long,
            device=device,
        )
        for row in records
    ]


@contextmanager
def mask(engine, indices, sites):
    """Omit selected contributions at the down projection on the current input."""
    from torch.nn import functional

    handles = []

    def install(ids):
        def hook(module, args, out):
            if module.bias is not None:
                raise ValueError("Unrecognized output projection")
            return functional.linear(
                args[0].index_select(-1, ids), module.weight.index_select(1, ids)
            )

        return hook

    try:
        blocks = core.layers_of(engine)
        for i in sites:
            handles.append(
                blocks[i].mlp.down_proj.register_forward_hook(install(indices[i]))
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def batches(tok):
    lookup = s.prepare(tok)
    return {
        k: (lookup[k], list(s.m.batches(tok, items)))
        for k, items in questions().items()
    }


def logits(engine, panels):
    import torch

    out = {}
    for name, (web, blocks) in panels.items():
        q = s.last(engine, web)
        z = torch.cat([s.last(engine, (x, end)) for x, end, _ in blocks])
        out[name] = (q, z)
    return out


def measurements(out, panels):
    import torch

    result = {}
    for key, (web, rules) in out.items():
        pair = s.scores(web)
        labels = torch.cat([gold for _, _, gold in panels[key][1]])
        hit = rules.argmax(1) == labels
        logp = rules.log_softmax(-1).gather(1, labels[:, None]).mean()
        result[key] = {
            "web": mean(pair["score"]),
            "joint": pair["joint"],
            "rule": float(logp),
            "exact": int(hit.sum()),
            "sets": int(hit.view(-1, 6).all(1).sum()),
        }
    return result


def check_equal(a, before):
    import torch

    if a.keys() != before.keys() or any(
        not torch.equal(x, y) for k in a for x, y in zip(a[k], before[k], strict=True)
    ):
        raise ValueError("Activation rollback changed outputs")


def compare(a, both):
    import torch

    if a.keys() != both.keys():
        raise ValueError("Unmatched comparison")
    pairs = [(x, y) for k in a for x, y in zip(a[k], both[k], strict=True)]
    return {
        "exact": all(torch.equal(x, y) for x, y in pairs),
        "maximum": max(float((x - y).abs().max()) for x, y in pairs),
        "different": sum(int((x.argmax(1) != y.argmax(1)).sum()) for x, y in pairs),
    }


def decode(g, path, sha):
    if checksum(path) != sha:
        raise ValueError("Different file")
    return b.f.o.table(g.GGUFReader(str(path)))


def parent(engine, book):
    import torch

    params = dict(engine.model.named_parameters())
    names = tensors.native_names()
    if set(params) != set(names.values()) or set(names) != set(book):
        raise ValueError("Unknown parameter set")
    for key, name in names.items():
        x = tensors.decode(book[key], "cuda")
        if ".ffn_down." in key:
            if torch.count_nonzero(x[:, b.f.WIDTH :]):
                raise ValueError("Active spare channels")
            x = x[:, : b.f.WIDTH]
        elif ".ffn_gate." in key or ".ffn_up." in key:
            x = x[: b.f.WIDTH]
        params[name].copy_(x.reshape_as(params[name]))


def condensed(engine, book, indices):
    import torch

    out = []
    for i, (source, ids) in enumerate(zip(core.remember(engine), indices, strict=True)):
        new = []
        for j, (key, w) in enumerate(zip(b.f.o.names(i), source, strict=True)):
            val = tensors.decode(book[key], "cuda")
            if not torch.equal(val, w.index_select(int(j == 2), ids)):
                raise ValueError("Deployed weights disagree with mask")
            new.append(val)
        out.append(tuple(new))
    return out


def trial(engine, panels, indices, physical):
    previous = core.remember(engine)
    full = logits(engine, panels)
    with mask(engine, indices, range(len(indices))):
        active = logits(engine, panels)
    check_equal(logits(engine, panels), full)
    try:
        core.restore(engine, physical)
        actual = logits(engine, panels)
    finally:
        core.restore(engine, previous)
    check_equal(logits(engine, panels), full)
    return {
        "match": compare(active, actual),
        "active": measurements(active, panels),
        "physical": measurements(actual, panels),
    }


def analyze(engine, cfg, g):
    data = read(b.DONE)["records"]
    panels = batches(engine.tok)
    parent(engine, decode(g, b.o.path(b.SOURCE), cfg["base"]))
    before = fingerprint(engine.model)
    result = {PARENT: measurements(logits(engine, panels), panels)}
    single = []
    for k in b.KEYS:
        indices = coordinates(data, k, "cuda")
        if k == "cut-joint":
            for i in range(b.f.N):
                with mask(engine, indices, [i]):
                    single.append(measurements(logits(engine, panels), panels))
                if (i + 1) % 5 == 0:
                    print("Tested layers", i + 1, flush=True)
        weights = condensed(engine, decode(g, b.path(k), cfg["files"][k]), indices)
        result[k] = trial(engine, panels, indices, weights)
        del weights
        if fingerprint(engine.model) != before:
            raise ValueError("Unexpected model change")
        print("Verified mask and file", k, result[k]["match"], flush=True)
    return {"scores": result, "single": single}


def checked():
    rec = read(DONE)
    if (
        rec["spec"] != spec()
        or len(rec["data"]["single"]) != b.f.N
        or rec["digest"] != digest(rec["data"])
    ):
        raise ValueError("Changed causal study")
    return rec["data"]


def run():
    import torch

    cfg = spec()
    engine, fp = load_checked(b.o.t.SOURCE)
    if fp != b.spec()["source"]:
        raise ValueError("Changed base")
    native = host_snapshot(engine.model)
    g = tensors.library()
    with torch.inference_mode():
        try:
            data = analyze(engine, cfg, g)
        finally:
            for name, w in engine.model.named_parameters():
                w.copy_(native[name])
        if fingerprint(engine.model) != fp:
            raise ValueError("Native model not restored")
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work(
        "cut-causal", DONE, ("./torch-run", "block_response.py"), (b.DONE, s.DONE)
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
