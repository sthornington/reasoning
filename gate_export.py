"""Export a rank-one evidence intervention on the packed 1.71B student."""

import math

import state_native as n
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, d = n.b, n.s.d
ROOT = n.ROOT / "evidence-axis"
DONE = ROOT / "verified.json"
INDEX = 19
SEED = 360401
RANK = d.RANK + 1
ALPHA = RANK * d.ALPHA / d.RANK
KEY = "native-steps"
EDITS = {
    "axis-pad": (0, None),
    "axis-minus": (-1, "matched"),
    "axis-null": (-1, "control"),
    "axis-plus": (1, "matched"),
    "axis-extra": (1, "control"),
}
FILES = dict(
    zip(
        EDITS,
        (
            "1.71B, rank nine control",
            "1.71B, remove match",
            "1.71B, remove sign control",
            "1.71B, double match",
            "1.71B, double sign control",
        ),
        strict=True,
    )
)
ALIASES = [
    "Latch",
    "Lever",
    "Mitten",
    "Mug",
    "Oven",
    "Paddle",
    "Paintbrush",
    "Pan",
    "Piano",
    "Pillow",
    "Pipe",
    "Plough",
    "Pump",
    "Rake",
    "Rocker",
    "Ruler",
    "Scarf",
    "Scissors",
    "Scraper",
    "Screw",
    "Shelf",
    "Shovel",
    "Sink",
    "Skillet",
    "Sock",
    "Spatula",
    "Stapler",
    "Stove",
    "Table",
    "Teapot",
    "Thimble",
    "Tire",
    "Toaster",
    "Tongs",
    "Towel",
    "Tray",
]


def path(k):
    if k not in FILES:
        raise ValueError("Unrecognized gate edit")
    return ROOT / (k + ".gguf")


def prompts():
    import gate_direction as gate

    if set(ALIASES) & set(gate.ALIASES):
        raise ValueError("Repeated alias")
    return {
        name: gate.g.prompts(name, aliases=ALIASES, seed=SEED) for name in gate.g.PANELS
    }


def config():
    import gate_direction as gate

    src = read(gate.DONE)
    if src["digest"] != digest(src["data"]):
        raise ValueError("Stale contrast")
    gate.validate(src["data"])
    origin = b.config()
    if (
        src["config"]["model"] != origin["narrow"]
        or src["config"]["adapter"] != n.checked(KEY)["sha256"]
    ):
        raise ValueError("Wrong parent")
    return {
        "version": 1,
        "model": origin["narrow"],
        "source": digest(src),
        "base_bytes": origin["bytes"],
        "base_parameters": origin["parameters"],
        "layer": INDEX,
        "rank": RANK,
        "alpha": ALPHA,
        "adapter_parameters": RANK * b.fold.f.N * (d.HIDDEN + b.fold.WIDTH),
        "parent": src["config"]["adapter"],
        "prompts": digest((gate.h.prompts("original"), prompts())),
    }


def augment(pair, weight, axis, sign):
    """Preserve BA exactly and append the signed effective output along the axis."""
    import torch

    a, b_out = pair
    if a.shape[0] != d.RANK or b_out.shape[1] != d.RANK or sign not in (-1, 0, 1):
        raise ValueError("Unexpected adapter shape or sign")
    left = a.new_zeros((1, a.shape[1]))
    right = b_out.new_zeros((b_out.shape[0], 1))
    if sign:
        if (
            axis.shape != (a.shape[1],)
            or weight.shape != (b_out.shape[0], a.shape[1])
            or not math.isclose(float(axis.norm()), 1.0, abs_tol=2e-5)
        ):
            raise ValueError("Incompatible direction")
        vec = axis.float()
        left[0] = vec
        right[:, 0] = sign * (
            (weight.float() @ vec) / (d.ALPHA / d.RANK)
            + b_out.float() @ (a.float() @ vec)
        )
    return torch.cat((a, left), 0), torch.cat((b_out, right), 1)


def run():
    import torch

    import gate_direction as gate

    gate.checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    h = gate.h
    with torch.no_grad(), b.narrow(b.config()) as (engine, g):
        params = b.load_adapter(g, n.path(KEY), cfg["parent"], b.fold.WIDTH)
        batches = {
            name: h.c.batch(engine.tok, rows) for name, rows in prompts().items()
        }
        train = h.c.batch(engine.tok, h.prompts("original"))
        module = h.s.n.base.core.layers_of(engine)[INDEX].mlp.down_proj
        captures = []

        def save(_, args):
            x = args[0]
            captures.append(x[torch.arange(24, device=x.device), train[1]].clone())

        def logits(batch):
            return h.x.base.s.last(engine, batch)

        def measure(factors):
            with d.install(engine, factors):
                return {name: logits(batch) for name, batch in batches.items()}

        initial = logits(train)
        with d.install(engine, params):
            parent = logits(train)
            handle = module.register_forward_pre_hook(save)
            try:
                if not torch.equal(logits(train), parent):
                    raise ValueError("Capture changed evaluation")
            finally:
                handle.remove()
        [x] = captures
        axes = gate.axes(x)
        if (
            abs(
                float(axes["matched"] @ axes["control"])
                - read(gate.DONE)["data"][str(INDEX)]["cosine"]
            )
            > 1e-5
        ):
            raise ValueError("Mismatched fitted contrasts")
        reference = measure(params)
        edits = {}
        for k, (sign, mode) in EDITS.items():
            factors = [
                augment(pair, module.weight, axes.get(mode), sign if i == INDEX else 0)
                for i, pair in enumerate(params)
            ]
            active = measure(factors)
            reloaded = d.export(g, path(k), factors, alpha=ALPHA)
            check = measure(reloaded)
            if any(not torch.equal(check[name], active[name]) for name in batches):
                raise ValueError("Reload changed logits")
            if not torch.equal(initial, logits(train)):
                raise ValueError("Change persisted after removing adapter")
            edits[k] = {
                "sha256": checksum(path(k)),
                "bytes": path(k).stat().st_size,
                "panels": {name: h.measure(z) for name, z in check.items()},
            }
            print(k, sum(p["groups"] for p in edits[k]["panels"].values()), flush=True)
        if any(
            not torch.equal(z, reference[name]) for name, z in measure(params).items()
        ):
            raise ValueError("Parent changed")
    if cfg != config():
        raise ValueError("Changed deployment")
    data = {
        "edits": edits,
        "parent": {name: h.measure(z) for name, z in reference.items()},
    }
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(data):
    edits = data["edits"]
    if (
        set(edits) != set(EDITS)
        or len({v["sha256"] for v in edits.values()}) != len(EDITS)
        or len({v["bytes"] for v in edits.values()}) != 1
    ):
        raise ValueError("Incomplete controls")
    for k, item in edits.items():
        if (
            item["sha256"] != checksum(path(k))
            or item["bytes"] != path(k).stat().st_size
        ):
            raise ValueError("Stale deployment")
    labels = set(prompts())
    for records in (data["parent"], *[v["panels"] for v in edits.values()]):
        if set(records) != labels:
            raise ValueError("Missing evaluation")
        for v in records.values():
            if (
                len(v["margins"]) != 6
                or not all(map(math.isfinite, v["margins"]))
                or not 0 <= v["groups"] <= 6
                or not all(2 * v["groups"] <= v[key] <= 12 for key in ("web", "fact"))
            ):
                raise ValueError("Invalid margin")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale evidence edit")
    validate(doc["data"])
    return doc["data"]


def job():
    import gate_direction as gate
    from campaign import Work

    return Work(
        "export-gate-direction", DONE, ("./torch-run", "gate_export.py"), (gate.DONE,)
    )


def pooled(records):
    from statistics import mean

    return [
        mean(pair)
        for group in ("A", "B")
        for pair in zip(
            records[group + " first"]["margins"],
            records[group + " last"]["margins"],
            strict=True,
        )
    ]


def report():
    if not DONE.exists():
        return []
    from statistics import mean

    from card_order_report import contrast
    from followups import row

    data = checked()
    cfg = read(DONE)["config"]
    size = cfg["base_bytes"] + data["edits"]["axis-pad"]["bytes"]
    records = {
        KEY: data["parent"],
        **{k: v["panels"] for k, v in data["edits"].items()},
    }
    lines = [
        "### Does the one-dimensional effect survive export?",
        "",
        f"We [added one term at layer 19](ACTIVATIONS.md#can-the-layer-19-direction-change-a-deployed-decision) and padded the other layers with zeros. The unchanged base holds {cfg['base_parameters']:,} parameters. Each new adapter holds {cfg['adapter_parameters']:,}. Together they occupy {size:,} bytes. The rank-nine control has no active ninth term. Each new file was reloaded and its logits matched the in-memory edit exactly.",
        "",
        "The four panels use 36 new names, twelve pairs with a distractor per pair and both card orders. Drop is the reduction in the preference for the correct tool relative to the rank-nine control. Positive counts pairs where the drop exceeded that of the corresponding sign control. The 95% interval resamples twelve pairs after averaging both orders. These are first-token scores on decoded weights in PyTorch. Autonomous performance is measured separately.",
        "",
        "| Adapter | Margin | Drop | Drop vs sign control | Positive /12 | Interval | Card /48 | Web /48 | All /96 | Groups /24 |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    base = mean(pooled(records["axis-pad"]))
    for k, panels in records.items():
        control = {"axis-minus": "axis-null", "axis-plus": "axis-extra"}.get(k)
        margin = mean(pooled(panels))
        delta = (
            contrast(pooled(records[control]), pooled(panels))
            if control
            else ("–",) * 3
        )
        card, web, groups = (
            sum(v[field] for v in panels.values())
            for field in ("fact", "web", "groups")
        )
        lines.append(
            row(
                FILES.get(k, "1.71B, rank eight parent"),
                f"{margin:+.3f}",
                f"{base - margin:+.3f}",
                *delta,
                card,
                web,
                card + web,
                groups,
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    run()
