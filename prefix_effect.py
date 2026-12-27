"""Test where a narrow model loses the effect of a premise during generation."""

import math
import random
from statistics import mean

import drift_fit as drift
import trace_width as w
from core_fit import assign, backbone_of, layers_of, remember, restore
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked, replace_outputs
from skills_probe import digest

ROOT = w.BASE / "prefix"
DONE = ROOT / "effects.json"
SPLITS = {
    "map": (976243, 2),
    "rep": (976244, 4),
    "fit": (976245, 12),
    "test": (976246, 4),
}
LIMIT = 96
OFFSETS = list(range(0, LIMIT + 1, 4))
COUNT = 4
LAYERS = list(range(26))
SEED = 882711
SETS = ("selected", "weak", "random")
BATCH = 4


def questions(split):
    seed, n = SPLITS[split]
    cases = panel(
        seed, "eval" if split in ("rep", "test") else "fit", dict.fromkeys(KINDS, 4)
    )
    rows = [
        q for kind in KINDS for q in [c for c in cases if c.domain == kind][: 2 * n]
    ]
    if len(rows) != len(KINDS) * 2 * n or any(
        a.uid[:-1] != b.uid[:-1] or a.answer == b.answer
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("Incomplete counterfactual pair")
    return rows


def spec():
    identifiers = drift.spec()
    tasks = {k: questions(k) for k in SPLITS}
    if len({r.prompt for qs in tasks.values() for r in qs}) != sum(
        map(len, tasks.values())
    ):
        raise ValueError("Repeated input")
    return {
        "reference": identifiers["reference"],
        "source": identifiers["source"],
        "inputs": {k: digest(qs) for k, qs in tasks.items()},
        "batch": BATCH,
        "limit": LIMIT,
        "offsets": OFFSETS,
        "count": COUNT,
        "seed": SEED,
        "version": 1,
    }


def crossed(queries, prefixes):
    """Each generated prefix accompanies both questions of its own pair."""
    if len(queries) != len(prefixes) or not queries or len(queries) % 2:
        raise ValueError("Missing matched prefix")
    for i in range(0, len(queries), 2):
        if queries[i] == queries[i + 1]:
            raise ValueError("No change to question")
        for work in prefixes[i : i + 2]:
            if len(work) > LIMIT or any(t in (2, 35) for t in work):
                raise ValueError("Unexpected closure")
            for q in queries[i : i + 2]:
                yield q + work, [len(q) - 1 + min(j, len(work)) for j in OFFSETS]


def encode(queries, prefixes, pad, device):
    import torch

    data = list(crossed(queries, prefixes))
    width = max(len(x) for x, _ in data)
    ids = torch.tensor([x + [pad] * (width - len(x)) for x, _ in data], device=device)
    ends = torch.tensor([y for _, y in data], device=device)
    return ids, ends


def batches(parent, split):
    for qs, ps in w.generate(parent, split, items=questions(split), limit=LIMIT):
        for start in range(0, len(qs), 2 * BATCH):
            a = qs[start : start + 2 * BATCH]
            b = ps[start : start + 2 * BATCH]
            yield encode(a, b, parent.tok.pad_token_id, "cuda"), [len(v) for v in b]


def logits(engine, batch):
    import torch

    ids, ends = batch
    h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
    selected = h[torch.arange(len(ids), device=ids.device)[:, None], ends]
    return (
        engine.model.lm_head(selected)
        .float()
        .reshape(len(ids) // 4, 2, 2, ends.size(1), -1)
    )


def focus(prob, ends):
    """Indices are selected by the parent only, once for both questions."""
    import torch

    sensitivity = 0.5 * (prob[:, :, 0] - prob[:, :, 1]).abs().sum(-1)
    # Right padding and early closure can leave several identical final positions.
    valid = torch.ones_like(ends[::2], dtype=torch.bool)
    valid[:, 1:] = ends[::2, 1:] > ends[::2, :-1]
    valid = valid.reshape_as(sensitivity)
    chosen = sensitivity.masked_fill(~valid, -1).argsort(
        dim=-1, descending=True, stable=True
    )[..., :COUNT]
    salient = torch.zeros_like(valid).scatter_(-1, chosen, True) & valid
    return salient, valid


def scores(student, reference, masks):
    """Average over valid offsets first, then over the two prefix sources."""
    import torch

    diff = student - reference
    tv = 0.5 * diff.abs().sum(-1).mean(2)
    error = 0.25 * (diff[:, :, 0] - diff[:, :, 1]).abs().sum(-1)
    change = 0.5 * (reference[:, :, 0] - reference[:, :, 1]).abs().sum(-1)

    def avg(x, mask):
        return ((x * mask).sum(-1) / mask.sum(-1)).mean(-1)

    salient, valid = masks
    return torch.stack(
        (avg(error, salient), avg(error, valid), avg(tv, valid), avg(change, salient)),
        dim=-1,
    ).tolist()


def select(data):
    effects = {
        i: mean(b[0] - x[0] for b, x in zip(data["small"], data[str(i)], strict=True))
        for i in LAYERS
    }
    top = sorted(LAYERS, key=lambda i: -effects[i])[:COUNT]
    weak = sorted((i for i in LAYERS if i not in top), key=lambda i: abs(effects[i]))[
        :COUNT
    ]
    control = random.Random(SEED).sample(
        [i for i in LAYERS if i not in top + weak], COUNT
    )
    return {"selected": top, "weak": weak, "random": control}


def intervention(small, parent, sites):
    return replace_outputs(
        *[[layers_of(e)[i].mlp for i in sites] for e in (small, parent)]
    )


def measure(small, parent, data, targets):
    import torch

    values = {"small": [], **{k: [] for k in targets}}
    for batch, _ in data:
        truth = logits(parent, batch)
        ref = truth.softmax(-1)
        masks = focus(ref, batch[1])
        baseline = logits(small, batch)
        values["small"].extend(scores(baseline.softmax(-1), ref, masks))
        with intervention(small, parent, LAYERS):
            if not torch.equal(logits(small, batch), truth):
                raise ValueError("Full restoration did not reproduce parent")
        for label, sites in targets.items():
            with intervention(small, parent, sites):
                candidate = logits(small, batch)
            values[label].extend(scores(candidate.softmax(-1), ref, masks))
            if label in SETS:
                before = remember(small)
                donor = remember(parent)
                try:
                    for i in sites:
                        assign(layers_of(small)[i], donor[i])
                    if not torch.equal(logits(small, batch), candidate):
                        raise ValueError("Literal swap disagrees with intervention")
                finally:
                    restore(small, before)
        if not torch.equal(logits(small, batch), baseline):
            raise ValueError("Changed small model after rollback")
    return values


def validate(record):
    data = record["results"]
    if (
        record["spec"] != spec()
        or record["digest"] != digest(data)
        or set(data) != {"map", "rep"}
        or set(record["lengths"]) != set(data)
    ):
        raise ValueError("Unmatched study")
    for split, tests in data.items():
        n = len(questions(split))
        lengths = record["lengths"][split]
        required = set(SETS) | {"small"}
        if split == "map":
            required.update(map(str, LAYERS))
        if (
            set(tests) != required
            or len(lengths) != n
            or any(type(x) is not int or not 0 <= x <= LIMIT for x in lengths)
        ):
            raise ValueError("Missing test")
        for rows in tests.values():
            if len(rows) != n // 2 or any(
                len(row) != 4
                or not all(math.isfinite(x) and 0 <= x <= 1.0001 for x in row)
                for row in rows
            ):
                raise ValueError("Invalid scores")
            if any(a[3] != b[3] for a, b in zip(tests["small"], rows, strict=True)):
                raise ValueError("Changed reference")
    if record["sites"] != select(data["map"]):
        raise ValueError("Changed selection")
    return record


def load():
    parent, b = load_checked(w.PARENT)
    small, a = load_checked(drift.SOURCE)
    cfg = spec()
    if (a, b) != (cfg["source"], cfg["reference"]) or any(
        len(layers_of(e)) != len(LAYERS) for e in (parent, small)
    ):
        raise ValueError("Unmatched checkpoints")
    return small, parent


def run():
    import torch

    cfg = spec()
    results = {}
    lengths = {}
    with torch.inference_mode():
        small, parent = load()
        for split in ("map", "rep"):
            data = list(batches(parent, split))
            lengths[split] = [x for _, n in data for x in n]
            if split == "map":
                single = measure(small, parent, data, {str(i): [i] for i in LAYERS})
                selection = select(single)
                print("Sites", selection, flush=True)
            result = measure(small, parent, data, selection)
            if split == "map":
                if single["small"] != result["small"]:
                    raise ValueError("Changed baseline")
                result.update(single)
            results[split] = result
            print("Finished", split, flush=True)
        if (
            fingerprint(small.model) != cfg["source"]
            or fingerprint(parent.model) != cfg["reference"]
        ):
            raise ValueError("Failed model rollback")
    write(
        DONE,
        validate(
            {
                "spec": cfg,
                "lengths": lengths,
                "sites": selection,
                "results": results,
                "digest": digest(results),
            }
        ),
    )


def job():
    from campaign import Work

    return Work(
        "prefix-effect",
        DONE,
        ("./torch-run", "prefix_effect.py"),
        (w.done(drift.BASE),),
    )


if __name__ == "__main__":
    run()
