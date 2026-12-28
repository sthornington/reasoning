"""Choose a smaller set of projected adapter layers by paired premise sensitivity."""

import itertools
import math

import rule_null as n
from inquiry import write
from skills_probe import digest
from width_study import read

r, f, p = n.r, n.f, n.p
PARENT = n.HALF
SEED = 831973
SPLITS = {"discovery": ("fit", 32), "replication": ("eval", 16)}
SITES = [4, 7, 17, 25]
SUBSETS = [s for size in range(5) for s in itertools.combinations(SITES, size)]


def evidence(split):
    role, count = SPLITS[split]
    qs = [
        q
        for q in r.live.panel(SEED, role, dict.fromkeys(r.live.KINDS, 4))
        if q.domain == "evidence"
    ]
    if len(qs) != 2 * count or any(
        a.uid[:-1] != b.uid[:-1]
        or {a.answer, b.answer} != {"A", "B"}
        or a.prompt == b.prompt
        for a, b in zip(qs[::2], qs[1::2], strict=True)
    ):
        raise ValueError("Bad correction contrast")
    return qs


def examples(split):
    qs = evidence(split)
    return qs + list(r.validate_cases()[split])


def encoded(tok, split):
    qs = examples(split)
    prompts = [(r.live.DIRECT, q.prompt) for q in qs]
    ids = r.live.pr.tokenize(tok, prompts)
    answers = [tok.encode(" " + v, add_special_tokens=False) for v in ("A", "B")]
    if any(len(x) != 1 for x in answers) or answers[0] == answers[1]:
        raise ValueError("Changed answer encoding")
    count = 2 * SPLITS[split][1]
    rules = r.cached(split, "deliberating")
    if any(
        rules[pr] != v
        for pr, v in zip(prompts[count:], ids["deliberating"][count:], strict=True)
    ):
        raise ValueError("Changed rule prompt")
    return ids["deliberating"], ids["direct"][:count], [x[0] for x in answers]


KEEP, CONTROL = r.rm.SUBSET
DONE = f.marker(KEEP)
TOKENS = {
    "discovery": "63c1b8e3da03bd00f4a145a79db5fbdad614a7cbac5f8f69a21b825fe87f501b",
    "replication": "656db76a157aa429b5204a7edfb65d0d971af5861b51e2bef7b0f35333151a0b",
}


def config():
    parent = f.checked(PARENT)
    if parent["rank"] != 4 or parent["layers"] != SITES:
        raise ValueError("Wrong parent")
    used = {
        q.prompt
        for qs in (
            r.fresh.panel()[0],
            r.repeat.panel()[0],
            r.live.fresh(),
            r.live.questions(),
            r.panels()["train"],
            r.panels()["eval"],
        )
        for q in qs
    }
    for split in SPLITS:
        qs = examples(split)
        unique = {q.prompt for q in qs}
        if len(unique - used) != len(qs):
            raise ValueError("Reused question")
        used.update(unique)
    return {
        "version": 1,
        "source": n.config()["source"],
        "inputs": TOKENS,
        "questions": digest([examples(k) for k in SPLITS]),
        "parent": parent,
        "sites": SITES,
    }


def tag(subset):
    return "+".join(map(str, subset)) or "empty"


def errors(baseline, full, trial, count):
    """Relative squared errors of responses to changed premises, one per domain."""
    if (
        baseline.shape != full.shape
        or trial.shape != full.shape
        or baseline.ndim != 2
        or not 0 < 2 * count < len(full)
        or len(full) % 2
    ):
        raise ValueError("Incomplete premise pairs")

    def change(x):
        return x[::2].float() - x[1::2].float()

    a, b, c = map(change, (baseline, full, trial))
    result = []
    for idx, target in [(slice(None, count), a), (slice(count, None), b)]:
        scale = float((a[idx] - b[idx]).square().sum())
        if not 0 < scale < math.inf:
            raise ValueError("No measured contrast")
        value = float((c[idx] - target[idx]).square().sum()) / scale
        if not 0 <= value < math.inf:
            raise ValueError("Nonfinite activation error")
        result.append(value)
    return result


def select(metrics):
    # Direct readouts and all held-out scores are excluded.
    candidates = sorted(
        (sum(metrics[tag(sub)]["errors"]), sub) for sub in SUBSETS if len(sub) == 2
    )
    if candidates[0][0] >= candidates[-1][0]:
        raise ValueError("Uninformative calibration")
    return {KEEP: list(candidates[0][1]), CONTROL: list(candidates[-1][1])}


def batches(tok, split, device):
    import torch

    payload = encoded(tok, split)
    if digest(payload) != TOKENS[split]:
        raise ValueError("Input drift")
    opened, closed, ids = payload
    seq = opened + closed
    data = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, device=device) for x in seq],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    positions = (
        torch.arange(len(seq), device=device),
        data.new_tensor([len(x) - 1 for x in seq]),
    )
    labels = data.new_tensor(
        [ids if q.answer == "A" else ids[::-1] for q in evidence(split)]
    )
    return (data, positions), labels


def scan(engine, body, factors, split, exported=None):
    import torch

    batch, labels = batches(engine.tok, split, "cuda")
    count = SPLITS[split][1]

    def forward(sites, params):
        with f.install(body, sites, params):
            return f.s.x.forward(body, batch)

    def replay(sub):
        return forward(sub, [factors[i] for i in sub])

    base = replay(())
    full = replay(SITES)
    metrics = {}
    tests = {}
    for sub in SUBSETS:
        v = base if not sub else full if len(sub) == len(SITES) else replay(sub)
        if len(sub) == 2:
            tests[tuple(sub)] = v
        logits = engine.model.lm_head(v[-len(labels) :]).float().gather(1, labels)
        margin = logits[:, 0] - logits[:, 1]
        metrics[tag(sub)] = {
            "errors": errors(
                base[: -len(labels)], full[: -len(labels)], v[: -len(labels)], count
            ),
            "margin": margin.tolist(),
        }
        print(split, tag(sub), metrics[tag(sub)]["errors"], flush=True)

    def verify(sites, loaded):
        if not torch.equal(tests[tuple(sites)], forward(sites, loaded)):
            raise ValueError("Subset changed during export")
        if torch.equal(tests[tuple(sites)], base) or torch.equal(
            tests[tuple(sites)], full
        ):
            raise ValueError("Missing change")
        if not torch.equal(base, replay(())) or not torch.equal(full, replay(SITES)):
            raise ValueError("Rollback mismatch")

    if exported is not None:
        for sites, loaded in exported.values():
            verify(sites, loaded)
    return metrics, verify


def trial(engine, gg, body, cfg):
    params = p.split.load(gg, PARENT, cfg["parent"], "cuda")
    factors = dict(zip(SITES, params, strict=True))
    panel, verify = scan(engine, body, factors, "discovery")
    chosen = select(panel)
    files, exported = {}, {}
    for k, sites in chosen.items():
        files[k], loaded = p.export(gg, k, sites, [factors[i] for i in sites], rank=4)
        verify(sites, loaded)
        exported[k] = (sites, loaded)
    del verify
    replica, _ = scan(engine, body, factors, "replication", exported)
    return {"files": files, "discovery": panel, "replication": replica}


def validate(data):
    for split, (_, count) in SPLITS.items():
        table = data[split]
        if set(table) != {tag(s) for s in SUBSETS}:
            raise ValueError("Incomplete factorial study")
        for v in table.values():
            if (
                len(v["errors"]) != 2
                or not all(0 <= x < math.inf for x in v["errors"])
                or len(v["margin"]) != 2 * count
                or not all(map(math.isfinite, v["margin"]))
            ):
                raise ValueError("Incomplete subset readouts")
        if table[tag(())]["errors"] != [0, 1] or table[tag(SITES)]["errors"] != [1, 0]:
            raise ValueError("Wrong reference")
    files = data["files"]
    if (
        set(files) != set(r.rm.SUBSET)
        or len({m["sha256"] for m in files.values()}) != 2
        or len({m["bytes"] for m in files.values()}) != 1
    ):
        raise ValueError("Unmatched exports")
    for k, sites in select(data["discovery"]).items():
        v = files[k]
        if (
            v["layers"] != sites
            or v["rank"] != 4
            or v["alpha"] != 8
            or v["adapter_parameters"] != 2 * 4 * (6144 + 3072)
            or v["sha256"] != f.checksum(f.path(k))
            or v["bytes"] != f.path(k).stat().st_size
        ):
            raise ValueError("Unexpected selected file")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed layer selection")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-subset",
        DONE,
        ("./torch-run", "rule_subset.py"),
        (n.DONE, r.INPUTS, f.marker(n.PARENT)),
    )


if __name__ == "__main__":
    cfg = config()
    data = p.execute(cfg, trial)
    if cfg != config():
        raise ValueError("Inputs changed")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
