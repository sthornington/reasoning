"""Repair arithmetic while preserving tool responses in the same rank-four adapter."""

import math
import random
from functools import lru_cache

import rule_balance_path as calc
import rule_pair_spaces as spaces
import rule_recover_stage as stage
from binding_portable import checksum
from digit_stage import tokens
from inquiry import write
from skills_probe import digest
from width_study import read

p, q, mix = spaces.p, spaces.q, spaces.mix
anchor, fit = p.anchor, q.fit
ROOT = spaces.ROOT / "math"
DONE = ROOT / "guard.json"
PARENT = spaces.PARENT
ARMS = ("math-joint", "math-read", "math-after", "math-permuted", "math-throughout")
JOINT, READ, AFTER, PERMUTED, THROUGHOUT = ARMS
reset = "math-restored"
CONTROLS = {
    name: (PARENT, p.PARENT, mix.WIDE, *(k for k in ARMS if k != name)) for name in ARMS
}
SEED, RATE = 729031, 0.0005
STEPS, HOLD = 64, 32
PIN = "6f3b9df219b885820dc0b4640aa79f06b2709402b1d1f66662ae8db80f26ec1e"
FORMATS = ("direct", "expression")
PROBES = ("protected", "reserved")
WORDS = (
    "Compute the product of {} and {}. Give only the number.",
    "What number results from multiplying {} by {}? Respond with the number alone.",
)


def path(name):
    if name not in ARMS:
        raise ValueError("Unexpected arithmetic fit")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return p.model(PARENT)


def job():
    from campaign import Work

    return Work(
        "rule-math-guard",
        DONE,
        ("./torch-run", "rule_math_guard.py"),
        (p.DONE, spaces.DONE, anchor.DONE, fit.opening.DONE),
    )


@lru_cache(maxsize=1)
def examples():
    from rule_product_alone import keys

    used = set(calc.reserved())
    for a, b, *_ in calc.histories():
        used.update(keys(a, b))
    pool = [
        (a, b)
        for a in range(10, 99)
        for b in range(10, 90)
        if b % 10 != 9 and 100 <= a * b < a * (b + 1) < 1000
    ]
    random.Random(SEED).shuffle(pool)
    selected = []
    for a, b in pool:
        pair = keys(a, b)
        if not pair & used:
            selected.append((a, b))
            used.update(pair)
        if len(selected) == 2 * STEPS + HOLD:
            return tuple(selected)
    raise ValueError("Not enough independent multiplications")


def material(tok):
    live = q.ex.live
    factors = [(a, b + side) for a, b in examples() for side in (0, 1)]
    prompts = live.pr.tokenize(
        tok,
        [
            (live.DIRECT, WORDS[int(i >= 4 * STEPS)].format(a, b))
            for i, (a, b) in enumerate(factors)
        ],
    )
    groups = []
    for i, (a, b) in enumerate(factors):
        expression = f"{a}*{b}="
        target = str(a * b)
        for text in (" ", expression, target):
            if tok.decode(tokens(text)) != text:
                raise ValueError("Unexpected arithmetic encoding")
        groups.append(
            (
                (prompts["direct"][i] + tokens(" "), tokens(target)),
                (prompts["deliberating"][i] + tokens(expression), tokens(target)),
            )
        )
    for one, two in zip(groups[::2], groups[1::2], strict=True):
        for j, ((x, y), (z, w)) in enumerate(zip(one, two, strict=True)):
            changes = [b - a for a, b in zip(x, z, strict=True) if a != b]
            if changes != [1] * (j + 1) or y == w or len(y) != 3 or len(w) != 3:
                raise ValueError("Not a matched arithmetic pair")
    if len({tuple(x) for g in groups for x, _ in g}) != len(groups) * 2:
        raise ValueError("Duplicate arithmetic prompt")
    return [
        [item for g in groups[i : i + 4] for item in g] for i in range(0, 4 * STEPS, 4)
    ], {key: [g[i] for g in groups[4 * STEPS :]] for i, key in enumerate(FORMATS)}


def tools():
    lessons, reserve = p.schedule(anchor.material(True)[0])
    return {
        "protected": [g for g, _ in lessons[:2]],
        "reserved": [g for g, _ in reserve],
    }


def config():
    return {
        "version": 1,
        "start": read(p.DONE)["digest"],
        "wide": read(anchor.DONE)["digest"],
        "tools": digest(read(fit.opening.DONE)),
        "arms": list(ARMS),
        "sites": anchor.SITES,
        "factors": digest(examples()),
        "words": list(WORDS),
        "seed": SEED,
        "rate": RATE,
        "steps": STEPS,
        "soft": stage.MIX,
    }


def constrain(weights, prior, bases):
    import torch

    with torch.no_grad():
        for (a, _), (before, _), basis in zip(weights, prior, bases, strict=True):
            a.copy_(before.float() + anchor.project(a - before.float(), basis))


def train(engine, prior, lessons, teacher, method, bases):
    import torch

    if method not in (JOINT, READ, THROUGHOUT) or len(lessons) != STEPS:
        raise ValueError("Incorrect arithmetic schedule")
    torch.manual_seed(SEED)
    weights = [
        (
            torch.nn.Parameter(a.float().clone()),
            torch.nn.Parameter(b.float().clone(), requires_grad=method == JOINT),
        )
        for a, b in prior
    ]
    params = [v for pair in weights for v in pair if v.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    losses = []
    head = engine.model.lm_head
    with torch.enable_grad(), fit.attach(engine, anchor.SITES, weights):
        for i, (group, (key, target)) in enumerate(
            zip(lessons, teacher, strict=True), 1
        ):
            if digest(group) != key:
                raise ValueError("Unmatched wider student prefix")
            opt.param_groups[0]["lr"] = (
                RATE * min(i / 5, 1) * (0.55 + 0.45 * math.cos(math.pi * i / STEPS))
            )
            opt.zero_grad(set_to_none=True)
            batch = q.pack(engine, group)
            h = stage.states(engine, batch)
            with torch.no_grad():
                donor = head(target.to(h.device))
            loss, hard, soft = stage.objective(
                head(h),
                batch[1][2],
                h.new_full((len(h),), 1 / len(h), dtype=torch.float32),
                donor,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            if method == THROUGHOUT:
                constrain(weights, prior, bases)
            losses.append([float(hard.detach()), float(soft.detach())])
            if i in (1, 16, 32, 48, STEPS):
                print(
                    "Arithmetic",
                    method,
                    i,
                    *[round(x, 5) for x in losses[-1]],
                    flush=True,
                )
    return [(a.detach().half(), b.detach().half()) for a, b in weights], losses


def matched(prior, edited, bases, shuffle):
    """Project only the change in A. Match ||B delta A|| per site after rounding."""
    import torch

    rng = torch.Generator().manual_seed(SEED + 1)
    result = []
    for (x, y), (a, b), basis in zip(prior, edited, bases, strict=True):
        if not b.equal(y):
            raise ValueError("Output changed")
        if shuffle:
            basis = basis[torch.randperm(len(basis), generator=rng).to(basis.device)]
        delta = a.float() - x.float()
        remaining = anchor.project(delta, basis)
        source, kept = [spaces.norm((z, b.float())) for z in (delta, remaining)]
        if not 0 < kept <= 1.001 * source:
            raise ValueError("Degenerate protected update")
        stored = (x.float() + remaining * (source / kept)).half()
        ratio = spaces.norm((stored.float() - x.float(), b.float())) / source
        if not abs(ratio - 1) <= 0.005:
            raise ValueError("Unmatched strength after rounding")
        result.append((stored, y))
    return result


def measures(prior, edited, bases, joint):
    rows = []
    for (x, y), (a, b), space in zip(prior, edited, bases, strict=True):
        if not joint and not b.equal(y):
            raise ValueError("Unexpected output update")
        # Represent BA - YX as a rank-eight map without forming the dense matrix.
        import torch

        u = torch.cat([a, x]).float()
        v = torch.cat([b, -y], dim=1).double()
        change = spaces.norm((u.double(), v))
        inside = spaces.norm(((u @ space).double(), v))
        if not 0 < change or not 0 <= inside <= 1.001 * change:
            raise ValueError("Invalid response in protected space")
        rows.append([2 * change, inside / change])
    return rows


def predictions(engine, groups):
    result = []
    for group in groups:
        batch = q.pack(engine, group)
        rows, _, gold = batch[1]
        winner = q.forward(engine, batch).argmax(1)
        for i in range(len(group)):
            ix = rows == i
            result.append((winner[ix].tolist(), gold[ix].tolist()))
    return result


def score_tools(before, current):
    counts = [0] * 7
    for (old, gold), (new, target) in zip(before, current, strict=True):
        if target != gold or not target:
            raise ValueError("Tool target changed")
        for u, v, y in zip(old, new, gold, strict=True):
            for j, flag in enumerate(
                (True, u == y, v == y, u != y == v, u == y != v, u != v)
            ):
                counts[j] += int(flag)
        counts[6] += int(new == gold)
    return counts


def arithmetic(engine, held):
    result = {}
    for k, items in held.items():
        rows = predictions(engine, [items[j : j + 8] for j in range(0, len(items), 8)])
        result[k] = [
            [x == y for x, y in zip(pred, gold, strict=True)] for pred, gold in rows
        ]
    return result


def validate_arithmetic(data):
    if set(data) != set(FORMATS):
        raise ValueError("Missing arithmetic context")
    for rows in data.values():
        if len(rows) != 2 * HOLD or any(
            len(r) != 3 or any(type(x) is not bool for x in r) for r in rows
        ):
            raise ValueError("Incomplete arithmetic predictions")


def validate_tools(data):
    if set(data) != set(PROBES):
        raise ValueError("Missing protected or reserved responses")
    for key, n in zip(PROBES, (24, 72), strict=True):
        total, old, new, gained, lost, moved, complete = data[key]
        if not (
            all(type(x) is int and x >= 0 for x in data[key])
            and n <= total <= n * 24
            and max(old, new, moved) <= total
            and new == old + gained - lost
            and lost <= old
            and gained <= total - old
            and gained + lost <= moved <= total - old + lost
            and complete <= n
        ):
            raise ValueError("Invalid response counts")


def validate(data, base, *, adapter_file=path, model_file=model):
    if set(data["files"]) != set(ARMS) or data["prefixes"] != 1738:
        raise ValueError("Changed tool basis or arithmetic arms")
    errors = data["basis"]
    if len(errors) != len(anchor.SITES) or any(
        len(pair) != 2 or not all(0 <= x < 1e-3 for x in pair) for pair in errors
    ):
        raise ValueError("Missing activation checks")
    validate_arithmetic(data["wide"])
    validate_arithmetic(data["start"])
    validate_tools(data["tools"])
    if any(any(row[3:6]) for row in data["tools"].values()):
        raise ValueError("Inconsistent parent")
    digests = {base["sha256"]}
    for k in ARMS:
        v = data["files"][k]
        if (
            any(
                v[key] != base[key]
                for key in ("model", "widths", "bytes", "parameters", "adapter")
            )
            or v["sha256"] in digests
            or v["adapter"] != adapter_file(k).stat().st_size
            or v["bytes"] != model_file(k).stat().st_size + v["adapter"]
        ):
            raise ValueError("Duplicate model or different deployment cost")
        digests.add(v["sha256"])
        validate_arithmetic(v["held"])
        validate_tools(v["tools"])
        if any(v["tools"][x][:2] != data["tools"][x][:2] for x in PROBES):
            raise ValueError("Changed reference tool predictions")
        if set(v["tests"]) != set(p.trade.m.STAGES):
            raise ValueError("Missing split")
        for split in v["tests"].values():
            mix.validate(split)
        if len(v["geometry"]) != len(anchor.SITES) or not all(
            0 < norm < math.inf and 0 <= fraction <= 1.001
            for norm, fraction in v["geometry"]
        ):
            raise ValueError("Invalid update measurements")
        if k in (AFTER, PERMUTED):
            if v["losses"] or any(
                abs(a[0] / b[0] - 1) > 0.005
                for a, b in zip(
                    v["geometry"], data["files"][READ]["geometry"], strict=True
                )
            ):
                raise ValueError("Projected update did not match strength")
        elif (
            len(v["losses"]) != STEPS
            or v["losses"][0] != data["files"][JOINT]["losses"][0]
            or not all(
                len(r) == 2 and all(-1e-5 <= x < math.inf for x in r)
                for r in v["losses"]
            )
        ):
            raise ValueError("Different initialization or incomplete training")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed arithmetic training run")
    validate(doc["data"], p.records()["files"][PARENT])
    return doc["data"]


def checked(file=None):
    data = records(file)
    if checksum(model(JOINT)) != data["files"][JOINT]["model"] or any(
        checksum(path(k)) != data["files"][k]["sha256"] for k in ARMS
    ):
        raise ValueError("Changed deployment")
    return data


def experiment(engine, gg, base):
    return fit_layout(engine, gg, base, p.path(PARENT), model(JOINT), path)


def fit_layout(engine, gg, base, adapter, packed, output):
    """Recompute tool directions on this file and fit the same five treatments."""
    lessons, held = material(engine.tok)
    if digest((lessons, held)) != PIN:
        raise ValueError("Arithmetic tokens changed")
    panel = mix.prepare(engine)
    tool_sets = tools()
    group = [v for batch in tool_sets["protected"] for v in batch]
    if len(anchor.unique(group)) != 1738:
        raise ValueError("Changed protection sample")
    wide = spaces.rank.original(gg, "cuda", mix.WIDE)
    prior = p.factors(gg, adapter, base)
    with fit.attach(engine, anchor.SITES, wide):
        teacher = stage.Training(engine, lessons).teacher
        data = {"wide": arithmetic(engine, held), "files": {}, "prefixes": 1738}
    book = q.m.base.decode(gg, packed, base["model"])
    with p.trade.b.f.apply(engine, book, [], sites=[]):
        with fit.attach(engine, anchor.SITES, prior):
            bases, data["basis"] = anchor.collect(engine, q.pack(engine, group), group)
            reference = {k: predictions(engine, v) for k, v in tool_sets.items()}

        def measure(weights):
            with fit.attach(engine, anchor.SITES, weights):
                return {
                    "held": arithmetic(engine, held),
                    "tools": {
                        k: score_tools(reference[k], predictions(engine, sets))
                        for k, sets in tool_sets.items()
                    },
                    "tests": {
                        k: mix.measure(engine, split) for k, split in panel.items()
                    },
                }

        start = measure(prior)
        if start["tests"] != base["tests"]:
            raise ValueError("Packed model failed to replay")
        data.update(start=start["held"], tools=start["tools"])
        trained_read = None
        for name in ARMS:
            if name in (AFTER, PERMUTED):
                if trained_read is None:
                    raise ValueError("Input-only training must precede projection")
                weights = matched(prior, trained_read, bases, name == PERMUTED)
                losses = []
            else:
                weights, losses = train(engine, prior, lessons, teacher, name, bases)
                if name == READ:
                    trained_read = weights
            expected = measure(weights)
            loaded = fit.down_lora.export(
                gg, output(name), weights, layers=anchor.SITES, alpha=8
            )
            if (
                any(
                    not a.equal(x) or not b.equal(y)
                    for (x, y), (a, b) in zip(weights, loaded, strict=True)
                )
                or measure(loaded) != expected
            ):
                raise ValueError("Changed on export or replay")
            data["files"][name] = {
                **{
                    key: base[key]
                    for key in ("model", "widths", "bytes", "parameters", "adapter")
                },
                "sha256": checksum(output(name)),
                "geometry": measures(prior, loaded, bases, name == JOINT),
                "losses": losses,
                **expected,
            }
            print("Verified arithmetic edit", name, flush=True)
        if measure(prior) != start:
            raise ValueError("Parent rollback failed")
    with fit.attach(engine, anchor.SITES, wide):
        if arithmetic(engine, held) != data["wide"]:
            raise ValueError("Wider rollback failed")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    base = p.checked()["files"][PARENT]
    anchor.checked()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(engine, gg, base)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed model or arithmetic schedule")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified arithmetic edits and rollback", flush=True)


if __name__ == "__main__":
    run()
