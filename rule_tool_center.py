"""Transfer a conditional shift to a rank-one edit on the last down projection."""

import math

import rule_switch_gap as gap
import rule_width_mix as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

old, h, q, b, m = mix.old, mix.h, mix.q, mix.b, mix.m
ROOT = old.ROOT / "centering"
DONE = ROOT / "study.json"
PARENT = old.HALF[0]
BASES = (mix.WIDE, old.PARENT, PARENT)
ARMS = ("center-matched", "center-common", "center-reversed")
reset = "center-restored"
CONTROLS = {
    k: (PARENT, mix.WIDE, *(other for other in ARMS if other != k)) for k in ARMS
}
RIDGE = 0.001
SITE = 25
GUARDS = 2 * sum(mix.SIZES.values()) - 48


def job():
    from campaign import Work

    return Work(
        "rule-tool-center",
        DONE,
        ("./torch-run", "rule_tool_center.py"),
        (old.DONE, gap.fc.DONE),
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unexpected correction")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return old.model(PARENT)


def config():
    return {
        "version": 1,
        "parent": read(old.DONE)["digest"],
        "site": SITE,
        "ridge": RIDGE,
        "material": old.r.PIN,
        "batch": m.BATCH,
    }


def desired(centers):
    """Each offset applies to both card states. They share a single regression."""
    a, c = centers
    both = (a + c) / 2
    return [[-v, -both, -w] for v, w in ((a, c), (a, c), (c, a), (c, a))] * 12


def solve(features, guards, shifts, scale, axis, ridge=RIDGE):
    import torch

    if (
        len(features) != len(shifts)
        or len(scale) != len(features)
        or ridge <= 0
        or not torch.isfinite(axis).all()
        or axis.norm() <= 0
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid projection inputs")
    # Work in pre-normalization residual units and solve all three systems at once.
    x = torch.cat([features, guards]).double()
    y = x.new_zeros((len(x), len(shifts[0])))
    y[: len(features)] = (
        x.new_tensor(shifts) * scale.double()[:, None] / axis.double().norm()
    )
    gram = x @ x.T
    penalty = ridge * gram.diag().mean()
    if not torch.isfinite(gram).all() or penalty <= 0:
        raise ValueError("Inactive features")
    gram.diagonal().add_(penalty)
    rows = torch.linalg.solve(gram, y).T @ x
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite fits")
    return rows.float()


def extend(params, row, direction, site=SITE):
    """Use alpha zero (unit multiplier in llama.cpp) and keep old coefficients."""
    import torch

    if site not in old.r.a.SITES or len(params) != len(old.r.a.SITES):
        raise ValueError("Wrong adapter sites")
    out = [(a, 2 * w) for a, w in params]
    index = old.r.a.SITES.index(site)
    a, w = out[index]
    if a.shape[0] != 4 or w.shape[1] != 4 or row.ndim != 1 or direction.ndim != 1:
        raise ValueError("Invalid final rank")
    out[index] = (
        torch.cat((a, row[None].to(a))),
        torch.cat((w, direction[:, None].to(w)), dim=1),
    )
    return out


def effective(params):
    # The torch hook has a built-in multiplier of two.
    return [(a, w * 0.5) for a, w in params]


def gather(engine, batch):
    """Capture the final feed-forward features and the residual before RMSNorm."""
    ids, (rows, cols, gold) = batch
    body = q.core.backbone_of(engine)
    x = []
    state = []

    def take(module, args):
        x.append(args[0][rows, cols])

    def residual(module, args):
        state.append(args[0][rows, cols])

    with (
        body.layers[SITE].mlp.down_proj.register_forward_pre_hook(take),
        body.norm.register_forward_pre_hook(residual),
    ):
        z = q.forward(engine, (ids, (rows, cols, gold)))
    if len(x) != 1 or len(state) != 1:
        raise ValueError("Unexpected hook coverage")
    raw = state[0]
    rms = (raw.float().square().mean(1) + body.norm.variance_epsilon).sqrt()
    return x[0], raw, rms, z


def metric(z, gold):
    return h.f.metrics(z, gold, z[:, m.c.FACT] - z[:, m.c.WEB])


def guards(engine, train):
    """Protect first and stop positions except for the openings being centered."""
    import torch

    down = q.core.backbone_of(engine).layers[SITE].mlp.down_proj
    keep = []
    for key, _, batch in mix.batches(engine, train):
        tokens, (rows, cols, labels) = batch
        ends = rows.bincount().cumsum(0) - 1
        starts = torch.cat([ends.new_zeros(1), ends[:-1] + 1])
        if not (labels[ends] == 2).all() or not (starts < ends).all():
            raise ValueError("Invalid response endpoints")
        which = ends if key in m.turns.KINDS[:4] else torch.cat([starts, ends])
        pos = (rows[which], cols[which])

        def collect(module, args, pos=pos):
            keep.append(args[0][pos])

        with down.register_forward_pre_hook(collect):
            h.replay.forward(q.core.backbone_of(engine), (tokens, pos))
    kept = torch.cat(keep)
    if len(kept) != GUARDS:
        raise ValueError("Missing protected states")
    return kept


def opening_batches(engine, items):
    for j in range(0, len(items), m.BATCH):
        batch = q.pack(engine, items[j : j + m.BATCH])
        if batch[1][2].tolist() != [m.c.FACT, m.c.WEB] * (m.BATCH // 2):
            raise ValueError("Unpaired tools")
        yield batch


def fit(engine, train, items, axis):
    import torch

    rows = []
    xs = []
    scales = []
    for batch in opening_batches(engine, items):
        x, _, rms, z = gather(engine, batch)
        rows += metric(z, batch[1][2])
        xs.append(x)
        scales.append(rms)
    centers = gap.fit(rows)
    weights = solve(
        torch.cat(xs), guards(engine, train), desired(centers), torch.cat(scales), axis
    )
    return list(centers), weights


def axis_of(body, head):
    return (
        head.weight[m.c.FACT].float() - head.weight[m.c.WEB].float()
    ) * body.norm.weight.float()


def replay(engine, panels, centers, axis):
    """Ideal tagged interventions use no fitted weights and are diagnostic only."""
    import torch

    body = q.core.backbone_of(engine)
    head = engine.model.lm_head
    wanted = axis.new_tensor(desired(centers))
    v = axis / axis.square().sum()
    tests = {}
    for label, items in panels.items():
        tests[label] = group = {"before": [], **{k: [] for k in ARMS}}
        for j, batch in enumerate(opening_batches(engine, items)):
            _, raw, rms, z = gather(engine, batch)
            gold = batch[1][2]
            group["before"] += metric(z, gold)
            targets = wanted[j * m.BATCH : (j + 1) * m.BATCH]
            for column, k in enumerate(ARMS):
                delta = (rms * targets[:, column])[:, None] * v
                changed = (raw.float() + delta).to(raw)
                scores = head(body.norm(changed)).float()
                group[k] += metric(scores, gold)
            if not torch.equal(z, q.forward(engine, batch)):
                raise ValueError("Residual change persisted")
    return tests


def measure(engine, panels):
    return {
        label: [
            row
            for batch in opening_batches(engine, items)
            for row in metric(q.forward(engine, batch), batch[1][2])
        ]
        for label, items in panels.items()
    }


def assemble(book, layout, params):
    """Install only a new set of factors, reusing each chosen physical tensor."""
    layers = [{n: book[i][n]} for i, n in enumerate(layout)]
    for i, v in zip(old.r.a.SITES, effective(params), strict=True):
        n = layout[i]
        layers[i][n] = (book[i][n][0], v)
    return layers


def check_rows(rows):
    if len(rows) != 48 or not all(
        len(v) == 3
        and all(map(math.isfinite, v))
        and v[2] in (0, 1)
        and (v[1] == 0 or v[2] == (v[1] > 0))
        for v in rows
    ):
        raise ValueError("Changed first token")


def validate(data, original):
    if set(data["trials"]) != set(BASES) or set(data["files"]) != set(ARMS):
        raise ValueError("Missing model")
    for base, trial in data["trials"].items():
        baseline = (
            original["controls"][base]
            if base in original["controls"]
            else original["files"][base]["tests"]
        )["actions"]
        if (
            trial["centers"] != list(gap.fit(baseline["Select"]))
            or set(trial["ideal"]) != set(h.PANELS)
            or set(trial["edited"]) != set(ARMS)
        ):
            raise ValueError("Changed fit")
        for label, v in trial["ideal"].items():
            if set(v) != {"before", *ARMS} or v["before"] != baseline[label]:
                raise ValueError("Changed initial decision")
            for rows in v.values():
                check_rows(rows)
        for arm, v in trial["edited"].items():
            if set(v) != set(h.PANELS) or not 0 < trial["norms"][arm] < math.inf:
                raise ValueError("Incomplete edit")
            for rows in v.values():
                check_rows(rows)
    parent = original["files"][PARENT]
    extra = parent["widths"][SITE] + q.m.HIDDEN
    costs = set()
    for arm, v in data["files"].items():
        if (
            v["parameters"] != parent["parameters"] + extra
            or v["widths"] != parent["widths"]
            or v["model"] != parent["model"]
            or v["bytes"] != parent["bytes"] - parent["adapter"] + v["adapter"]
            or v["adapter"] != path(arm).stat().st_size
            or not 0 <= v["adapter"] - parent["adapter"] - 2 * extra < 256
            or v["adapter"] + model(arm).stat().st_size != v["bytes"]
        ):
            raise ValueError("Different cost")
        costs.add(v["bytes"])
    if len(costs) != 1 or len({x["sha256"] for x in data["files"].values()}) != len(
        ARMS
    ):
        raise ValueError("Unmatched or identical files")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed study")
    validate(data, old.records())
    return data


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed deployment")
    return data


def study(engine, gg, original, source):

    panels = h.inputs(engine.tok)
    train = mix.prepare(engine)["selection"]
    if m.openings(train) != panels["Select"]:
        raise ValueError("Wrong calibration")
    body = q.core.backbone_of(engine)
    axis = axis_of(body, engine.model.lm_head)
    direction = axis / axis.norm()
    book = h.copies(engine, gg, source, all_masks=True)
    layouts = {
        mix.WIDE: [0] * h.DEPTH,
        old.PARENT: h.drops(source),
        PARENT: original["layouts"][PARENT],
    }
    fits = {}
    for key, layout in layouts.items():
        with b.change(engine, book, layout):
            fits[key] = fit(engine, train, panels["Select"], axis)
        print("Frozen shift and control fits", key, flush=True)

    data = {"trials": {}, "files": {}}
    for key, layout in layouts.items():
        centers, rows = fits[key]
        params = [book[i][layout[i]][1] for i in old.r.a.SITES]
        with b.change(engine, book, layout):
            ideal = replay(engine, panels, centers, axis)
        trial = {"centers": centers, "ideal": ideal, "edited": {}, "norms": {}}
        for name, row in zip(ARMS, rows, strict=True):
            stored = extend(params, row, direction)
            trial["norms"][name] = float(
                stored[-1][0][-1].float().norm() * stored[-1][1][:, -1].float().norm()
            )
            with b.change(engine, assemble(book, layout, stored), layout):
                actual = measure(engine, panels)
            if key == PARENT:
                parent = original["files"][key]
                saved = q.fit.down_lora.export(
                    gg, path(name), stored, layers=old.r.a.SITES, alpha=0
                )
                packed = q.m.base.decode(gg, model(name), parent["model"])
                with b.f.apply(engine, packed, effective(saved), sites=old.r.a.SITES):
                    if measure(engine, panels) != actual:
                        raise ValueError("Assembled and reloaded edits disagree")
                size = path(name).stat().st_size
                data["files"][name] = {
                    "model": parent["model"],
                    "sha256": checksum(path(name)),
                    "widths": parent["widths"],
                    "adapter": size,
                    "bytes": parent["bytes"] - parent["adapter"] + size,
                    "parameters": parent["parameters"]
                    + row.numel()
                    + direction.numel(),
                }
            trial["edited"][name] = actual
            print("Measured", key, name, flush=True)
        with b.change(engine, book, layout):
            if measure(engine, panels) != {
                label: v["before"] for label, v in ideal.items()
            }:
                raise ValueError("Changed original predictions")
        data["trials"][key] = trial
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = old.r.SOURCE.checked()
    original = old.checked()
    gg, src, sha, engine = mix.load_model()
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, original, source)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != before
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified three readouts and three adapter deployments", flush=True)


if __name__ == "__main__":
    run()
