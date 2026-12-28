"""Test the contribution of one learned evidence contrast to tool choice."""

from contextlib import contextmanager
from statistics import mean

import gate_factorial as g
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

w, h = g.w, g.h
KEY = "native-steps"
SEED = 674099
LAYERS = (19, 23)
ALIASES = [
    "Abacus",
    "Anvil",
    "Awning",
    "Basin",
    "Broom",
    "Bucket",
    "Button",
    "Cauldron",
    "Chair",
    "Clock",
    "Comb",
    "Compass",
    "Cork",
    "Cradle",
    "Crate",
    "Cupboard",
    "Cushion",
    "Desk",
    "Door",
    "Easel",
    "Faucet",
    "Fence",
    "Flute",
    "Fork",
    "Frame",
    "Funnel",
    "Goblet",
    "Handle",
    "Harmonica",
    "Hinge",
    "Hook",
    "Jar",
    "Jug",
    "Kettle",
    "Ladder",
    "Lamp",
]
DONE = g.ROOT / "direction.json"
MODES = (
    "base",
    "full",
    "matched",
    "control",
    "remainder",
    "remove matched",
    "remove control",
    "double matched",
    "double control",
)


def prompts(name):
    return g.prompts(name, aliases=ALIASES, seed=SEED)


def config():
    return {
        "version": 1,
        "model": w.config("small")["model"],
        "adapter": w.config("small")["edits"][KEY],
        "layers": list(LAYERS),
        "design": digest([h.prompts("original"), *[prompts(n) for n in g.PANELS]]),
        "source": digest(g.checked("small")[KEY]),
    }


def axes(x):
    import torch

    if x.ndim != 2 or len(x) != 24:
        raise ValueError("Expected six paired contrasts")
    a, b, c, d = x.float().reshape(6, 4, -1).unbind(1)
    matched = (a + d - b - c) / 2
    center = x.float().mean(0)
    center = center / center.norm().clamp_min(1e-8)
    result = {}
    for name, delta in (
        ("matched", matched),
        ("control", matched * matched.new_tensor([1, -1, -1, 1, 1, -1])[:, None]),
    ):
        u = delta.mean(0)
        u = u - center * (center @ u)
        if not torch.isfinite(u).all() or u.norm() < 1e-7:
            raise ValueError("No stable direction")
        result[name] = u / u.norm()
    return result


def swap(values, axis, rest=False):
    src = values.float()
    dest = src.reshape(12, 2, -1).flip(1).reshape_as(src)
    change = (dest - src) @ axis
    part = change[:, None] * axis
    return (dest - part if rest else src + part).to(values)


@contextmanager
def projected(module, ends, axis, rest):
    import torch

    def hook(_, args):
        x = args[0].clone()
        rows = torch.arange(len(x), device=x.device)
        x[rows, ends] = swap(x[rows, ends], axis, rest)
        return (x, *args[1:])

    handle = module.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def weight_change(matrices, axis, sign):
    import torch

    if sign not in (-1, 1):
        raise ValueError("Invalid scale")
    copies = [m.clone() for m in matrices]
    try:
        for m, original in zip(matrices, copies, strict=True):
            base = original.float()
            m.copy_(base + sign * (base @ axis)[:, None] * axis)
            if not torch.isfinite(m).all() or torch.equal(m, original):
                raise ValueError("Ineffective or nonfinite update")
        yield
    finally:
        for m, original in zip(matrices, copies, strict=True):
            m.copy_(original)


def run():
    import torch

    cfg = config()
    data = {}
    with torch.no_grad(), w.b.narrow(w.b.config()) as (engine, library):
        params = w.b.load_adapter(
            library, w.n.path(KEY), cfg["adapter"], w.b.fold.WIDTH
        )
        batches = {n: h.c.batch(engine.tok, prompts(n)) for n in g.PANELS}
        original = h.c.batch(engine.tok, h.prompts("original"))

        def logits(batch):
            return h.x.base.s.last(engine, batch)

        raw = logits(original)
        with h.s.d.install(engine, params):
            before = logits(original)
            for i in LAYERS:
                module = h.s.n.base.core.layers_of(engine)[i].mlp.down_proj
                captures = []

                def grab(_, args, values=captures):
                    x = args[0]
                    values.append(
                        x[torch.arange(24, device=x.device), original[1]]
                        .detach()
                        .clone()
                    )

                handle = module.register_forward_pre_hook(grab)
                try:
                    if not torch.equal(before, logits(original)):
                        raise ValueError("Capture changed logits")
                finally:
                    handle.remove()
                [training] = captures
                directions = axes(training)
                records = {}
                data[str(i)] = {
                    "cosine": float(directions["matched"] @ directions["control"]),
                    "records": records,
                }
                for name, batch in batches.items():
                    baseline = logits(batch)
                    results = {"base": h.measure(baseline)}
                    with h.exchange(engine, [i], batch[1]):
                        results["full"] = h.measure(logits(batch))
                    for mode in ("matched", "control", "remainder"):
                        with projected(
                            module,
                            batch[1],
                            directions["control" if mode == "control" else "matched"],
                            mode == "remainder",
                        ):
                            results[mode] = h.measure(logits(batch))
                    if not torch.equal(baseline, logits(batch)):
                        raise ValueError("Swap rollback failed")
                    for mode, axis in directions.items():
                        for label, sign in (("remove", -1), ("double", 1)):
                            with weight_change(
                                (module.weight, params[i][0]), axis, sign
                            ):
                                results[label + " " + mode] = h.measure(logits(batch))
                            if not torch.equal(baseline, logits(batch)):
                                raise ValueError("Weight rollback failed")
                    records[name] = results
                    print(i, name, flush=True)
            if not torch.equal(before, logits(original)):
                raise ValueError("Original changed")
        if not torch.equal(raw, logits(original)):
            raise ValueError("Adapter rollback failed")
    if cfg != config():
        raise ValueError("Changed inputs")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(data):
    import math

    if set(data) != set(map(str, LAYERS)):
        raise ValueError("Missing layers")
    for item in data.values():
        if not -1.001 <= item["cosine"] <= 1.001 or set(item["records"]) != set(
            g.PANELS
        ):
            raise ValueError("Incomplete panels")
        for name, recs in item["records"].items():
            if (
                set(recs) != set(MODES)
                or recs["base"] != data["19"]["records"][name]["base"]
            ):
                raise ValueError("Inconsistent baseline")
            for v in recs.values():
                if (
                    len(v["margins"]) != 6
                    or not all(map(math.isfinite, v["margins"]))
                    or not 0 <= v["groups"] <= 6
                    or not all(2 * v["groups"] <= v[k] <= 12 for k in ("fact", "web"))
                ):
                    raise ValueError("Invalid intervention")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Unverified edit")
    validate(doc["data"])
    return doc["data"]


def pooled(records, key):
    return [
        mean(pair)
        for label in ("A", "B")
        for pair in zip(
            records[label + " first"][key]["margins"],
            records[label + " last"][key]["margins"],
            strict=True,
        )
    ]


def report():
    if not DONE.exists():
        return []
    lines = [
        "### How much of the card match travels in one direction?",
        "",
        "We [fit a single direction](ACTIVATIONS.md#does-one-direction-carry-the-evidence-match-at-layer-19) on the original catalog of the 1.71B model trained on worked steps. A sign control reverses half the training contrasts. The new test has twelve pairs of names and two card orders. Full exchanges the entire final activation between two prompts. Matched, control and remainder exchange just the specified component. Remove and double directly change both weight matrices that read this activation at every position. These are temporary in-memory changes.",
        "",
        "Drop measures how much the intervention weakened the preference for the right tool. A positive comparison means a larger drop than the corresponding sign control. Count the two card orders together for the twelve comparisons. Correct counts first tool tokens over the entire vocabulary. Full groups require all four tokens correct, counting orders separately. The numbers do not measure complete tool use.",
        "",
        "| Layer | Intervention | Margin | Drop | Drop vs control | Positive vs control /12 | Card /48 | Web /48 | Correct /96 | Full groups /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for layer, item in checked().items():
        records = item["records"]
        base = mean(pooled(records, "base"))
        for mode in MODES:
            values = pooled(records, mode)
            gap = count = "–"
            if "matched" in mode:
                ref = pooled(records, mode.replace("matched", "control"))
                gap = f"{mean(ref) - mean(values):+.3f}"
                count = sum(x > y for x, y in zip(ref, values, strict=True))
            lines.append(
                row(
                    layer,
                    mode,
                    f"{mean(values):+.3f}",
                    f"{base - mean(values):+.3f}",
                    gap,
                    count,
                    sum(r[mode]["fact"] for r in records.values()),
                    sum(r[mode]["web"] for r in records.values()),
                    sum(r[mode]["fact"] + r[mode]["web"] for r in records.values()),
                    sum(r[mode]["groups"] for r in records.values()),
                )
            )
    return [*lines, ""]


def job():
    from campaign import Work

    return Work(
        "gate-direction",
        DONE,
        ("./torch-run", "gate_direction.py"),
        (g.marker("small"),),
    )


if __name__ == "__main__":
    run()
