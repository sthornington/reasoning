"""Compose the worked and immediate-answer adapters at their original rank."""

import math
import random
from contextlib import contextmanager
from statistics import mean

import next_lookup as x
import state_bridge as bridge
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = bridge.s
ROOT = s.ROOT / "composition"
DONE = ROOT / "fit.json"
N = s.n.b.f.N
COUNT = 6
SEED = 290487
SELECTED = "mix-selected"
RANDOM = "mix-random"
WEAK = "mix-weak"
AVERAGE = "mix-average"
FILES = {
    SELECTED: "Selected six",
    RANDOM: "Random six",
    WEAK: "Quiet six",
    AVERAGE: "Rank-eight mean",
}


def path(k):
    if k not in FILES:
        raise ValueError("Unknown composition")
    return ROOT / (k + ".gguf")


def spec():
    sources = {k: s.checked(k) for k in s.NATIVE}
    if len({v["batches"] for v in sources.values()}) != 1:
        raise ValueError("Mismatched lessons")
    return {
        "version": 1,
        "sources": {k: v["sha256"] for k, v in sources.items()},
        "model": s.n.b.checked(s.n.SOURCE)["sha256"],
        "seed": SEED,
        "count": COUNT,
        "inputs": digest([x.prompts(p) for p in x.PANELS]),
        "rank": s.d.RANK,
    }


def merit(margins):
    # Three response policies. A correct refusal to search again and the
    # two required searches all receive equal weight.
    return -mean(math.log1p(math.exp(-abs(v))) + max(0, -v) for v in margins)


def plans(original, singles):
    if len(original) != 36 or len(singles) != N or any(len(v) != 36 for v in singles):
        raise ValueError("Unbalanced responses")
    changes = [[a - b for a, b in zip(row, original, strict=True)] for row in singles]
    if not all(math.isfinite(z) for v in changes for z in v):
        raise ValueError("Nonfinite margin")
    selected = []
    y = list(original)
    for _ in range(COUNT):
        scores = {
            j: merit([a + b for a, b in zip(y, v, strict=True)])
            for j, v in enumerate(changes)
            if j not in selected
        }
        i = max(scores, key=scores.get)
        selected.append(i)
        y = [a + b for a, b in zip(y, changes[i], strict=True)]
    quiet = sorted(range(N), key=lambda i: sum(z * z for z in changes[i]))[:COUNT]
    return {
        SELECTED: sorted(selected),
        RANDOM: sorted(random.Random(SEED).sample(range(N), COUNT)),
        WEAK: sorted(quiet),
    }


def projected(left, right):
    """Best approximation to the mean update by Frobenius norm, via two thin QR factorizations."""
    import torch

    a, b = left
    c, d = right
    if a.shape != c.shape or b.shape != d.shape or a.shape[0] != b.shape[1]:
        raise ValueError("Mismatched ranks")
    rank = a.shape[0]
    q, r = torch.linalg.qr(torch.cat((b, d), 1).float(), mode="reduced")
    p, t = torch.linalg.qr(torch.cat((a, c), 0).T.float(), mode="reduced")
    u, w, v = torch.linalg.svd(0.5 * (r @ t.T), full_matrices=False)
    h = w[:rank].sqrt()
    return (h[:, None] * (v[:rank] @ p.T)).to(a), ((q @ u[:, :rank]) * h).to(b)


@contextmanager
def swap(engine, original, alternative, sites):
    """Only change the live contribution for the nominated layers."""
    handles = []

    def hook(i):
        def replace(mod, args, out):
            return out + s.d.adapter(
                args[0], *(alternative if i in sites else original)[i]
            )

        return replace

    try:
        for i, layer in enumerate(s.n.base.core.layers_of(engine)):
            handles.append(layer.mlp.down_proj.register_forward_hook(hook(i)))
        yield
    finally:
        for h in handles:
            h.remove()


def observation(logits):
    import torch

    if logits.shape[0] != 36 or x.CONDITIONS != ("absent", "present", "other"):
        raise ValueError("Unrecognized evidence conditions")
    web = logits[:, x.base.s.WEB].logsumexp(1)
    answer = logits[:, x.base.s.ANSWER].logsumexp(1)
    margin = (web - answer).reshape(-1, 3)
    margin[:, 1] *= -1
    action = logits.argmax(1).reshape(-1, 3)
    ok = torch.isin(action, action.new_tensor(x.base.s.WEB))
    ok[:, 1] = torch.isin(action[:, 1], action.new_tensor(x.base.s.ANSWER))
    return {
        "margin": margin.flatten().tolist(),
        "right": ok.sum(0).tolist(),
        "all": int(ok.all(1).sum()),
    }


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    with s.card_focus.deployed(s.n.SOURCE) as (engine, g), torch.no_grad():
        a, b = [bridge.donor(g, k) for k in s.NATIVE]
        panels = x.batches(engine.tok)

        def logits():
            return {k: x.base.s.last(engine, v) for k, v in panels.items()}

        def observe(values):
            return {k: observation(v) for k, v in values.items()}

        def equal(values, control):
            if set(values) != set(control) or any(
                not torch.equal(v, control[k]) for k, v in values.items()
            ):
                raise ValueError("Unexpected intervention or failed rollback")

        raw = logits()
        results = {}
        with s.d.install(engine, a):
            before = logits()
        results["steps"] = observe(before)
        with s.d.install(engine, b):
            second = logits()
        with swap(engine, a, b, range(N)):
            equal(logits(), second)
        equal(logits(), raw)
        results["answers"] = observe(second)
        single = []
        for i in range(N):
            with swap(engine, a, b, {i}):
                single.append(observation(x.base.s.last(engine, panels["discovery"])))
            if (i + 1) % 5 == 0:
                print("Mapped", i + 1, flush=True)
        equal(logits(), raw)
        chosen = plans(
            results["steps"]["discovery"]["margin"], [v["margin"] for v in single]
        )
        meta = {}
        for k in FILES:
            if k == AVERAGE:
                params = [projected(l, r) for l, r in zip(a, b, strict=True)]
                with s.d.install(engine, params):
                    expected = logits()
            else:
                indices = set(chosen[k])
                params = [
                    r if i in indices else l
                    for i, (l, r) in enumerate(zip(a, b, strict=True))
                ]
                with swap(engine, a, b, indices):
                    expected = logits()
            equal(logits(), raw)
            factors = s.d.export(g, path(k), params)
            with s.d.install(engine, factors):
                after = logits()
                equal(after, expected)
                results[k] = observe(after)
            equal(logits(), raw)
            meta[k] = {"sha256": checksum(path(k)), "bytes": path(k).stat().st_size}
            print(
                k,
                chosen.get(k, []),
                [v["all"] for v in results[k].values()],
                flush=True,
            )
        with s.d.install(engine, a):
            equal(logits(), before)
    data = {"selection": chosen, "single": single, "edits": meta, "scores": results}
    if cfg != spec():
        raise ValueError("Changed inputs")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def validate(data):
    scores = data["scores"]
    if set(scores) != set(s.NATIVE) | set(FILES) or any(
        set(v) != set(x.PANELS) for v in scores.values()
    ):
        raise ValueError("Missing panel")
    if (
        plans(
            scores["steps"]["discovery"]["margin"],
            [v["margin"] for v in data["single"]],
        )
        != data["selection"]
    ):
        raise ValueError("Changed rank order")
    for rec in [
        *data["single"],
        *(v for item in scores.values() for v in item.values()),
    ]:
        if (
            len(rec["right"]) != 3
            or not 0 <= rec["all"] <= min(rec["right"]) <= max(rec["right"]) <= 12
            or len(rec["margin"]) != 36
            or not all(map(math.isfinite, rec["margin"]))
        ):
            raise ValueError("Incorrect routing statistics")
    if set(data["edits"]) != set(FILES):
        raise ValueError("Missing deployment")
    for k, m in data["edits"].items():
        if (
            m != {"sha256": checksum(path(k)), "bytes": path(k).stat().st_size}
            or m["bytes"] != s.path("steps").stat().st_size
        ):
            raise ValueError("Adapter size or identity mismatch")


def checked():
    doc = read(DONE)
    if doc["config"] != spec() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Invalid crossover study")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "state-composition",
        DONE,
        ("./torch-run", "state_mix.py"),
        tuple(s.marker(k) for k in s.NATIVE),
    )


if __name__ == "__main__":
    run()
