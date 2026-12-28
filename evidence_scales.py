"""Separate a conditional web decision from a common bias in the last FFN."""

import argparse
import math
import shutil
from functools import lru_cache

import packed_gain as pg
import web_reverse as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, w, p = r.t, r.w, r.s.p
writer = r.s.f.z.w
LAYER = 25
RIDGE = 0.002
STEP = 1.0
ARMS = {
    "14B": ("splitweb", "invertweb", "lowerweb"),
    "8B": ("esplitweb", "einvertweb", "elowerweb"),
}
RAISED = {"14B-up": ("plusweb", "liftweb"), "8B-up": ("eplusweb", "eliftweb")}
BORROW = {"14B-borrow": ("borrowweb",), "8B-borrow": ("eborrowweb",)}
RUNS = ARMS | RAISED | BORROW
ALIASES = (
    "Indigo",
    "Copper",
    "Feldspar",
    "Ochre",
    "Topaz",
    "Travertine",
    "Lapis",
    "Marble",
    "Rosewood",
    "Sienna",
    "Zircon",
    "Cobalt",
)


def parent(guide):
    if guide not in RUNS:
        raise ValueError("Invalid guide")
    return guide.split("-")[0]


def keys(guide):
    return [f"track-24-{v}" for v in RUNS[guide]]


def teacher_for(tag):
    return next(k for k, vals in RUNS.items() if tag in vals)


def marker(guide):
    if guide not in RUNS:
        raise ValueError("Unknown guide")
    return t.ROOT / f"evidence-scales-{guide}.json"


@lru_cache(maxsize=1)
def queries():
    """New names, wording, distractor cards and months on the fixed source snapshot."""
    g = w.g
    cat = read(g.h.x.h.SNAPSHOT)
    topics = g.book.TOPICS
    result = []
    for i, name in enumerate(topics):
        month = g.book.MONTHS[name]
        flag = cat[month]["magnitude"] >= 7.2
        options = [
            m
            for m in sorted(cat)
            if (cat[m]["magnitude"] >= 7.2) != flag
            and m != g.book.MONTHS[topics[i ^ 1]]
        ]
        wrong = options[(i + 1) % len(options)]
        spare = topics[(i + 5) % len(topics)]
        for above in (True, False):
            row = next(
                q
                for q in g.panel()
                if q["condition"] == "reading"
                and q["name"] == name
                and q["above"] == above
            )
            op = "reach at least" if above else "stay below"
            q = f"For the month assigned to the {name} exhibit, did the maximum worldwide earthquake magnitude {op} 7.2?"
            cards = [spare, name] if i % 2 == 0 else [name, spare]
            for seen in (wrong, month):
                result.append({**row, "q": q, "others": cards, "observation": seen})
    return result


@lru_cache(maxsize=1)
def fresh():
    g = w.g
    cat = read(g.h.x.h.SNAPSHOT)
    names = dict(zip(g.book.TOPICS, ALIASES, strict=True))
    result = []
    for row in queries():
        system, user = g.render(row, [], cat)
        for topic in row["others"]:
            if topic not in user:
                raise ValueError("Expected named card")
            user = user.replace(topic, names[topic])
        result.append((system, user))
    if len(set(result)) != 48 or set(result) & set(w.prompts(0) + w.prompts(1)):
        raise ValueError("Repeated evaluation prompts")
    return result


def donor(guide):
    return {"14B-borrow": "8B", "8B-borrow": "14B"}[guide]


def config(guide):
    source = r.source(parent(guide))
    baseline = t.checked(source)
    transfer = {}
    if guide in BORROW:
        other = donor(guide)
        original = t.checked(r.source(other))
        if original["drop"][LAYER] != baseline["drop"][LAYER]:
            raise ValueError("Different final channel maps")
        transfer = {
            "donor": checked(keys(other)[0])["sha256"],
            "donor_base": original["sha256"],
            "recipient_trial": read(marker(parent(guide)))["digest"],
        }
    return {
        **transfer,
        **t.spec(24),
        "scales_trial": 1,
        "guide": guide,
        "base": baseline["sha256"],
        "plan": digest(baseline["drop"]),
        "reverse": read(r.marker(parent(guide)))["digest"],
        "guard": p.TOKENS,
        "tool_tokens": p.f.a.TOKENS,
        "fresh": digest(fresh()),
        "old": w.TOKENS,
        "layer": LAYER,
        "ridge": RIDGE,
        "step": STEP,
        "bound": pg.BOUND,
    }


def splice(recipient, original, edited):
    """Return exact donor bytes only for identical packed parents and unchanged codes."""
    import numpy as np

    if any(
        x.dtype != np.uint8 or x.shape != recipient.shape
        for x in (recipient, original, edited)
    ) or not np.array_equal(recipient, original):
        raise ValueError("Different projection parents")
    a, b = (x.reshape(-1, 110) for x in (original, edited))
    if not np.array_equal(a[:, :108], b[:, :108]):
        raise ValueError("Donor codes changed")
    n = int(np.any(a[:, 108:] != b[:, 108:], axis=1).sum())
    if not n:
        raise ValueError("No scale changes")
    return edited.tobytes(), n


def borrow(gg, guide, cfg):
    import numpy as np

    other = donor(guide)
    paths = [
        t.path(k) for k in (r.source(parent(guide)), r.source(other), keys(other)[0])
    ]
    if [checksum(q) for q in paths] != [cfg["base"], cfg["donor_base"], cfg["donor"]]:
        raise ValueError("Changed transfer inputs")
    name = t.b.f.o.names(LAYER)[-1]

    def matrix(reader):
        (v,) = (v for v in reader.tensors if v.name == name)
        if int(v.tensor_type) != t.b.f.Q3 or v.data.size != t.b.f.HIDDEN * 24 * 110:
            raise ValueError("Unexpected final projection")
        return v

    src = gg.GGUFReader(str(paths[0]))
    target = matrix(src)
    peers = [matrix(gg.GGUFReader(str(q))) for q in paths[1:]]
    if any(not np.array_equal(target.shape, v.shape) for v in peers):
        raise ValueError("Different tensor shapes")
    payload, n = splice(target.data, *(v.data for v in peers))
    path = t.path(keys(guide)[0])
    tmp = path.with_suffix(".partial")
    shutil.copyfile(paths[0], tmp)
    start = target.data_offset
    end = start + len(payload)
    with tmp.open("r+b") as out:
        out.seek(start)
        out.write(payload)
    saved = gg.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != cfg["bytes"]
        or matrix(saved).data.tobytes() != payload
        or not np.array_equal(saved.data[:start], src.data[:start])
        or not np.array_equal(saved.data[end:], src.data[end:])
    ):
        raise ValueError("Transfer byte verification failed")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Different previous transfer")
    tmp.replace(path)
    return sha, [n]


def margin(logits):
    u = w.s.u
    web = list(u.a.h.WEB)
    other = [*u.a.h.FACT, *u.a.s.n.base.s.ANSWER]
    return logits[:, web].logsumexp(1) - logits[:, other].logsumexp(1)


def sensitivity(engine, batch, protect):
    """Linearize margins in independent multiplicative packed scales."""
    import torch

    ids, (rows, ends) = batch
    layer = t.core.layers_of(engine)[LAYER].mlp.down_proj
    cache = []

    def capture(module, args, out):
        y = out.detach().requires_grad_(True)
        cache.append((args[0][rows, ends].detach(), y))
        return y

    handle = layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = writer.logits(engine, batch)
            x, y = cache[0]
            if len(cache) != 1 or len(rows) != len(ids):
                raise ValueError("Unexpected projection count")
            if protect:
                best = logits.topk(2, dim=1).values
                objective = best[:, 0] - best[:, 1]
            else:
                objective = margin(logits)
            grad = torch.autograd.grad(objective.sum(), y)[0][rows, ends].float()
    finally:
        handle.remove()
    parts = t.contributions(x, layer.weight, t.b.BLOCK).permute(1, 2, 0)
    return (parts * grad.unsqueeze(-1)).flatten(1)


def targets(n, device, *, raised=False):
    import torch

    if n < 48:
        raise ValueError("Incomplete matched tool questions")
    # Within each question the order is read, facts, clean, conflicting.
    y = torch.zeros(n, 3, device=device)
    y[:48:4] = y.new_tensor([-1, 1, -1])
    y[3:48:4] = y.new_tensor([1, -1, -1])
    if raised:
        return STEP * torch.stack([y[:, 0] - y[:, 2], -y[:, 2]], dim=1)
    return STEP * y


def solve(jac, *, raised=False):
    import torch

    if jac.ndim != 2 or not torch.isfinite(jac).all():
        raise ValueError("Nonfinite or malformed sensitivity")
    y = targets(len(jac), jac.device, raised=raised)
    gram = jac @ jac.T
    scale = gram.diagonal().mean()
    if not 0 < scale < math.inf:
        raise ValueError("Inactive output")
    gram.diagonal().add_(RIDGE * scale)
    raw = jac.T @ torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    step = raw.clamp(-pg.BOUND, pg.BOUND)
    if not torch.isfinite(step).all() or (
        not raised and not torch.allclose(step[:, 0], -step[:, 1])
    ):
        raise ValueError("Bad paired directions")
    return step, jac @ step


def fit(engine, fold, *, raised=False):
    import torch

    reason, commands = fold
    groups = []
    for tasks, protect, tail in (
        (commands, False, False),
        (commands, True, True),
        (reason, True, False),
    ):
        rows = []
        for (ids, (ii, ends)), _, layout in tasks:
            lengths = ii.new_tensor([v[0] for v in layout])
            pos = lengths.cumsum(0) - (1 if tail else lengths)
            batch = (ids, (ii[pos], ends[pos]))
            if not torch.equal(ii[pos], torch.arange(len(ids), device=ii.device)):
                raise ValueError("Misaligned protected positions")
            rows.append(sensitivity(engine, batch, protect))
        groups.append(torch.cat(rows))
    if [len(m) for m in groups] != [48, 48, 32]:
        raise ValueError("Invalid guards")
    jac = torch.cat(groups)
    edits, pred = solve(jac, raised=raised)
    return [
        (d.reshape(t.b.f.HIDDEN, 24).cpu(), z.tolist())
        for d, z in zip(edits.T, pred.T, strict=True)
    ]


def summary(rows):
    if len(rows) != 48 or not all(
        math.isfinite(m) and type(b) is bool for m, b in rows
    ):
        raise ValueError("Missing or nonfinite decisions")
    wrong, readable = rows[::2], rows[1::2]
    a, b = [math.fsum(z[0] for z in v) / 24 for v in (wrong, readable)]
    return (
        a,
        b,
        a - b,
        sum(v[1] for v in wrong),
        sum(v[1] for v in readable),
        sum(x[1] and not y[1] for x, y in zip(wrong, readable, strict=True)),
    )


def verify(guide, doc):
    cfg = config(guide)
    data = doc["data"]
    base = r.source(parent(guide))
    orig = read(r.marker(parent(guide)))["data"][base]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data) != {base, *keys(guide)}
        or data[base]["sha256"] != cfg["base"]
        or data[base]["physical"] != orig["physical"]
        or len({v["sha256"] for v in data.values()}) != len(data)
    ):
        raise ValueError("Stale or mismatched scale trial")
    if guide in BORROW:
        other = donor(guide)
        own = parent(guide)
        baseline = verify(own, read(marker(own)))
        fitted = checked(keys(other)[0])
        result = data[keys(guide)[0]]
        if (
            data[base] != baseline[base]
            or result["changed"] != fitted["changed"]
            or result["forecast"] is not None
            or result["rms"] is not None
            or result["sha256"] in (cfg["donor"], baseline[keys(own)[0]]["sha256"])
        ):
            raise ValueError("Different transfer or unreproduced baseline")
    for k, v in data.items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or len(v["physical"]) != 2
            or len(v["panels"]) != 2
            or (
                k != base
                and (
                    not 0 < v["changed"] <= t.b.f.HIDDEN * 24
                    or (
                        guide not in BORROW
                        and (
                            not 0 < v["rms"] <= pg.BOUND
                            or len(v["forecast"]) != 128
                            or not all(map(math.isfinite, v["forecast"]))
                        )
                    )
                )
            )
        ):
            raise ValueError("Incomplete scale trial")
        for fold in v["physical"]:
            p.metrics(fold)
        for panel in v["panels"]:
            summary(panel["own"])
            if k != base:
                summary(panel["other"])
    return data


def checked(key):
    guide = teacher_for(t.role(key)[1])
    doc = read(marker(guide))
    record = verify(guide, doc)[key]
    return {**doc["config"], **record}


def job(guide):
    from campaign import Work

    if guide in BORROW:
        return Work(
            "evidence-scales-" + guide,
            marker(guide),
            ("./torch-run", "evidence_scales.py", parent(guide), "--borrow"),
            tuple(marker(g) for g in ARMS),
        )
    return Work(
        "evidence-scales-" + guide,
        marker(guide),
        (
            "./torch-run",
            "evidence_scales.py",
            parent(guide),
            *(["--raise-both"] if guide in RAISED else []),
        ),
        (marker(parent(guide)) if guide in RAISED else r.marker(guide),),
    )


def measure_edit(engine, panels, originals):
    estimates = []
    for seq, (_, old) in zip(panels, originals, strict=True):
        own, new = w.measure(engine, seq)
        rollback, _ = w.measure(engine, seq, (old, new, "restore"))
        if rollback != originals[len(estimates)][0]:
            raise ValueError("Activation rollback changed margins")
        paired, _ = w.measure(engine, seq, (old, new, "paired"))
        estimates.append({"own": own, "other": paired})
    return estimates


def run(guide):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(guide)
    source = r.source(parent(guide))
    src = t.path(source)
    drops = t.checked(source)["drop"]

    def validate():
        if (
            checksum(src) != cfg["base"]
            or checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
        ):
            raise ValueError("Changed source")

    validate()
    data = {}
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        folds = p.prepare(engine)
        panels = [
            w.encode(engine.tok)[0],
            w.s.u.a.s.live.pr.tokenize(engine.tok, fresh())["direct"],
        ]

        def physical():
            return [p.measure(engine, f) for f in folds]

        before = p.measure(engine, folds[0])
        with writer.decoded(engine, gg, src, drops, True):
            base = physical()
            learned = (
                [(None, None)]
                if guide in BORROW
                else fit(engine, folds[0], raised=guide in RAISED)
            )
            if physical() != base:
                raise ValueError("Sensitivity changed parent")
            originals = [w.measure(engine, seq) for seq in panels]
            data[source] = {
                "sha256": cfg["base"],
                "physical": base,
                "panels": [{"own": v} for v, _ in originals],
            }
        for k, (delta, forecast) in zip(keys(guide), learned, strict=True):
            if guide in BORROW:
                sha, counts = borrow(gg, guide, cfg)
            else:
                gains = [None] * LAYER + [1 + delta]
                sha, counts = pg.export(gg, src, k, gains, cfg, only=LAYER)
            with writer.decoded(engine, gg, t.path(k), drops, True, edited_down=LAYER):
                estimates = measure_edit(engine, panels, originals)
                data[k] = {
                    "sha256": sha,
                    "changed": counts[0],
                    "forecast": forecast,
                    "rms": float(delta.square().mean().sqrt())
                    if delta is not None
                    else None,
                    "physical": physical(),
                    "panels": estimates,
                }
                print(k, counts[0], [summary(z["own"]) for z in estimates], flush=True)
            if checksum(t.path(k)) != sha or p.measure(engine, folds[0]) != before:
                raise ValueError("Source replay failed")
    validate()
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(guide, doc)
    write(marker(guide), doc)
    checked(keys(guide)[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guide", choices=ARMS)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--raise-both", action="store_true")
    modes.add_argument("--borrow", action="store_true")
    args = cli.parse_args()
    run(args.guide + ("-up" if args.raise_both else "-borrow" if args.borrow else ""))
