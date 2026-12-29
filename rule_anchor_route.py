"""Restore teacher actions through directions outside an intact student's calculation span."""

import math
from contextlib import ExitStack
from statistics import mean

import rule_band
import rule_rank_sort as rank
import verb_style
from binding_portable import checksum
from inquiry import write
from rule_anchor_gain import anchor, fit, m, size
from skills_probe import digest
from width_study import read

ROOT = anchor.ROOT / "route"
DONE = ROOT / "trained.json"
ARMS = ("recover", "selective", "reversed", "response")
STAGES = ("after", "plain", "plain-prompt", "plain-response")
SKILLS = ("catalog", "both", "web", "reading", "logic", "riddle")
SITES = anchor.SITES
RIDGE = 0.01
PROMPT = 8
BATCH = 12


def job():
    from campaign import Work

    return Work(
        "rule-anchor-route",
        DONE,
        ("./torch-run", "rule_anchor_route.py"),
        (anchor.DONE, m.inputs.DONE),
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered factor edit")
    return ROOT / (arm + ".gguf")


def config():
    parents = anchor.checked()
    return {
        "version": 1,
        "source": digest({k: parents[k] for k in ("plain", "after")}),
        "model": anchor.config()["model"],
        "displays": digest(rule_band.training()),
        "puzzles": read(m.inputs.DONE)["digest"],
        "ridge": RIDGE,
        "positions": PROMPT,
        "parameters": fit.PARAMETERS,
        "sites": SITES,
        "batch": BATCH,
    }


def displays():
    sets = []
    for part, (expected, group) in enumerate(
        zip(rule_band.training(), verb_style.lessons(), strict=True)
    ):
        ordered = []
        for case in range(12):
            for style in (0, 2) if not part else (0, 2, 1, 3):
                rows = [group[case * 16 + j * 4 + style] for j in range(4)]
                lines = [rec["user"].splitlines() for rec in rows]
                changed = [
                    i
                    for i, (a, b) in enumerate(zip(lines[1], lines[2], strict=True))
                    if a != b
                ]
                if len(changed) != 1 or changed[0] not in (1, 2):
                    raise ValueError("Unmatched evidence displays")
                for kind, rec in zip(SKILLS[:4], rows, strict=True):
                    label = rule_band.WORDS.index(rec["gold"].split()[0])
                    if (rec["system"], rec["user"], label) != expected[len(ordered)]:
                        raise ValueError("Changed display")
                    ordered.append((kind, rec))
        if len(ordered) != len(expected):
            raise ValueError("Incomplete split")
        sets.append(ordered)
    return sets


def samples():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        anchor.native.live.LAB / m.base.b.o.t.SOURCE / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    train, groups = anchor.material(True)
    seen = {tuple(p) for batch in [*train, groups] for part in batch for p, _ in part}
    parts = []
    for prompts, puzzles in zip(displays(), m.inputs.checked(), strict=True):
        examples = [(kind, *m.nt.transfer.encode(tok, rec)) for kind, rec in prompts]
        examples.extend((k, p, y) for k, p, y in puzzles if k in SKILLS[4:])
        for k, p, y in examples:
            if tuple(p) in seen or len(p) <= PROMPT or not y or y[-1] != 2:
                raise ValueError("Overlapping or incomplete example")
            seen.add(tuple(p))
            if k in SKILLS[:4] and (
                p[-4:] != [34, 35, 6566, 1058]
                or y[0]
                not in {
                    "catalog": (19267,),
                    "both": (19267,),
                    "web": (1488,),
                    "reading": (57445, 14089),
                }[k]
            ):
                raise ValueError("Unexpected opening")
        parts.append(examples)
    if list(map(len, parts)) != [108, 204]:
        raise ValueError("Missing examples")
    return groups, parts


def positions(examples):
    slots = []
    kinds = []
    response = []
    for i, (k, p, y) in enumerate(examples):
        n = len(p) - 1
        if n < PROMPT or k not in SKILLS or len(y) < 2:
            raise ValueError("Missing prompt or response")
        before = [j * (n - 1) // (PROMPT - 1) for j in range(PROMPT)]
        slots.extend((i, j) for j in [*before, *range(n, n + len(y))])
        kinds.extend([k] * (PROMPT + len(y)))
        response.extend([False] * PROMPT + [True] * len(y))
    return slots, kinds, response


def masks(kinds, response):
    if not kinds or len(kinds) != len(response) or not set(kinds) <= set(SKILLS):
        raise ValueError("Unknown evidence class")
    return {
        "recover": [True] * len(kinds),
        "selective": [k != "web" for k in kinds],
        "reversed": [k != "both" for k in kinds],
        "response": [k != "web" and b for k, b in zip(kinds, response, strict=True)],
    }


def batches(engine, examples, device="cuda"):
    result = []
    for j in range(0, len(examples), BATCH):
        group = examples[j : j + BATCH]
        batch = m.nt.transfer.batch(
            [(p, t) for _, p, t in group], engine.tok.pad_token_id, device
        )
        result.append((group, batch))
    return result


def capture(engine, batches, after):
    import torch

    store = {i: [] for i in SITES}
    layers = m.base.core.layers_of(engine)
    kinds, phase = [], []

    def record(i, ix):
        def hook(module, args):
            store[i].append(args[0][ix].clone())

        return hook

    with fit.attach(engine, SITES, after):
        for group, batch in batches:
            slots, k, r = positions(group)
            kinds.extend(k)
            phase.extend(r)
            ix = tuple(torch.tensor(slots, device=batch[0].device).T)
            with ExitStack() as stack:
                for i in SITES:
                    stack.enter_context(
                        layers[i].mlp.down_proj.register_forward_pre_hook(record(i, ix))
                    )
                m.base.core.backbone_of(engine)(input_ids=batch[0], use_cache=False)
    if any(len(store[i]) != len(batches) for i in SITES):
        raise ValueError("Missing down projection")
    return store, masks(kinds, phase)


def solve(x, q, plain, after, keep):
    import torch
    import torch.nn.functional as F

    a, b = plain
    y, z = after
    if not torch.equal(b, z) or a.shape != y.shape or set(keep) != set(ARMS):
        raise ValueError("Mismatched parents")
    x = F.normalize(x.float(), dim=1)
    projected = anchor.project(x, q)
    target = x @ (a.float() - y.float()).T
    use = torch.tensor([keep[k] for k in ARMS], device=x.device, dtype=x.dtype).T
    if use.shape != (len(x), len(ARMS)):
        raise ValueError("Unmatched masks")
    rhs = (target[:, None, :] * use[:, :, None]).flatten(1)
    gram = projected @ projected.T
    penalty = RIDGE * gram.diagonal().mean()
    if not torch.isfinite(penalty) or penalty <= 0:
        raise ValueError("Missing independent signal")
    gram.diagonal().add_(penalty)
    dual = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    delta = anchor.project(dual.T @ projected, q)
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid solution")
    out = {}
    for method, piece, desired in zip(
        ARMS, delta.chunk(len(ARMS)), rhs.chunk(len(ARMS), dim=1), strict=True
    ):
        updated = (y.float() + piece).half()
        actual = updated.float() - y.float()
        residual = (x @ actual.T - desired).norm() / desired.norm()
        leakage = (actual @ q).norm() / actual.norm()
        pair = (updated, z)
        out[method] = (
            pair,
            [float(residual), float(leakage), size(pair) / size(plain)],
        )
    return out


def assess(engine, batches, method, inputs):
    parent = inputs["after"]
    values = []
    for group, batch in batches:
        if method in ("plain-prompt", "plain-response"):
            ctx = rank.substitute(
                engine, batch, parent, inputs["plain"], method.split("-")[1]
            )
        else:
            ctx = fit.attach(engine, SITES, inputs[method])
        with ctx:
            top, loss = rank.predictions(engine, batch)
        start = 0
        for k, _, target in group:
            end = start + len(target)
            values.append(
                (
                    k,
                    top[start] == target[0],
                    top[start:end] == target,
                    mean(loss[start:end]),
                )
            )
            start = end
        if start != len(top) or start != len(loss):
            raise ValueError("Wrong response counts")
    return values


def summarize(values):
    groups = {}
    for k in SKILLS:
        subset = [s for s in values if s[0] == k]
        groups[k] = [
            len(subset),
            sum(v[1] for v in subset),
            sum(v[2] for v in subset),
            mean(v[3] for v in subset),
        ]
    joint = []
    for a, b in zip(
        [r for r in values if r[0] == "both"],
        [r for r in values if r[0] == "web"],
        strict=True,
    ):
        joint.append([a[1] and b[1], a[2] and b[2]])
    return {"skills": groups, "pair": [sum(x) for x in zip(*joint, strict=True)]}


def validate(data):
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({rec["sha256"] for rec in files.values()}) != len(ARMS)
        or len({rec["bytes"] for rec in files.values()}) != 1
        or not 2 * fit.PARAMETERS
        < files["selective"]["bytes"]
        < 2 * fit.PARAMETERS + 65536
        or data["positions"] != 1937
    ):
        raise ValueError("Incomplete restoration")
    for item in files.values():
        if (
            len(item["layers"]) != len(SITES)
            or any(
                not (0 <= err < math.inf and 0 <= leak < 0.01 and 0 < scale < math.inf)
                for err, leak, scale in item["layers"]
            )
            or len(item["predictions"]) != 8
            or any(
                not (
                    n > 0
                    and 0 <= flips <= n
                    and 0 <= a < math.inf
                    and 0 <= b < math.inf
                )
                for n, flips, a, b in item["predictions"]
            )
        ):
            raise ValueError("Missing or leaking restoration")
    for name, n in (("fit", 24), ("check", 48)):
        if set(data[name]) != {*ARMS, *STAGES}:
            raise ValueError("Incomplete ablation")
        for trial in data[name].values():
            groups = trial["skills"]
            if set(groups) != set(SKILLS):
                raise ValueError("Incomplete tasks")
            for key, (count, first, exact, loss) in groups.items():
                if count != (n if key in SKILLS[:4] else 6) or not (
                    0 <= exact <= first <= count and 0 <= loss < math.inf
                ):
                    raise ValueError("Broken calibration")
            a, b = trial["pair"]
            if not (0 <= b <= a <= n) or any(
                not max(0, groups["both"][i] + groups["web"][i] - n)
                <= v
                <= min(groups["both"][i], groups["web"][i])
                for i, v in enumerate([a, b], 1)
            ):
                raise ValueError("Invalid paired contrast")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["config"] != config() or digest(data) != doc["digest"]:
        raise ValueError("Changed restoration study")
    validate(data)
    for name, item in data["files"].items():
        if (
            path(name).stat().st_size != item["bytes"]
            or checksum(path(name)) != item["sha256"]
        ):
            raise ValueError("Invalid edit")
    return data["files"]


def study(engine, gg, native, parts):
    import torch

    native_batches = [
        m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda") for group in native
    ]
    before = anchor.observe(engine, native_batches)
    refs = anchor.checked()
    factors = {k: rank.original(gg, "cuda", k) for k in ("plain", "after")}
    for name, params in factors.items():
        with fit.attach(engine, SITES, params):
            if (
                anchor.comparison(before, anchor.observe(engine, native_batches))
                != refs[name]["predictions"]
            ):
                raise ValueError("Changed parent behavior")
    space, _ = anchor.collect(engine, native_batches[0], native[0])
    train, test = (batches(engine, group) for group in parts)
    data = {"fit": {}, "check": {}, "files": {}}

    def probe(name):
        for key, source in (("fit", train), ("check", test)):
            data[key][name] = summarize(assess(engine, source, name, factors))
        if before != anchor.observe(engine, native_batches):
            raise ValueError("Activation rollback failed")
        print("Checked", name, data["check"][name]["pair"], flush=True)

    for name in STAGES:
        probe(name)
    records, keep = capture(engine, train, factors["after"])
    data["positions"] = len(keep["recover"])
    edits = {k: [] for k in ARMS}
    for i, q, p, a in zip(
        SITES, space, factors["plain"], factors["after"], strict=True
    ):
        solved = solve(torch.cat(records.pop(i)), q, p, a, keep)
        for name in ARMS:
            edits[name].append(solved[name])
        print("Solved layer", i, round(solved["selective"][1][1], 6), flush=True)
    for name in ARMS:
        params, info = zip(*edits[name], strict=True)
        with fit.attach(engine, SITES, params):
            active = anchor.observe(engine, native_batches)
        loaded = fit.down_lora.export(gg, path(name), params, layers=SITES, alpha=8)
        with fit.attach(engine, SITES, loaded):
            if active != anchor.observe(engine, native_batches) or active == before:
                raise ValueError("Changed or inactive exported weights")
        factors[name] = loaded
        data["files"][name] = {
            "sha256": checksum(path(name)),
            "bytes": path(name).stat().st_size,
            "layers": list(info),
            "predictions": anchor.comparison(before, active),
        }
    for name in ARMS:
        probe(name)
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    groups, parts = samples()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    gg = m.base.tensors.library()
    engine, _ = m.load_deployed(gg, m.base.decode(gg, src, cfg["model"]))
    fp = m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, groups, parts)
    if (
        config() != cfg
        or fp != m.base.fingerprint(engine.model)
        or checksum(src) != cfg["model"]
    ):
        raise ValueError("Changed base or records")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified action restoration", flush=True)


if __name__ == "__main__":
    run()
