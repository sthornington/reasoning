"""Select packed FFN blocks using the residual left by preceding physical cuts."""

import argparse
import math
import random
from contextlib import contextmanager

import block_cut as b
import core_fit as core
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = b.BASE / "trajectory"
WIDTHS = {24: "2.69B", 14: "2.08B"}
METHODS = {"match": "Matched error", "local": "Local only", "rotate": "Rotated error"}
REQUEST = {
    "request": "14B full command",
    "requestcontrol": "14B command control",
    "erequest": "8B full command",
    "erequestcontrol": "8B command control",
}
FINISH = {
    "finish": "14B after lookup",
    "finishcontrol": "14B lookup control",
    "efinish": "8B after lookup",
    "efinishcontrol": "8B lookup control",
}
WEB = {"earlyweb": "Layer 7 alone", "lateweb": "Layer 25 alone"}
CENTER_RULE = {
    "cuecontrast": "Paired contrast",
    "cuecommon": "Paired mean",
    "cueself": "Fit doubling",
    "cueopen": "Contrast without prefix protection",
}
STRENGTH_RULE = {"cluedouble": "Double clue signal", "cluehalf": "Half clue signal"}
SIGNED_RULE = {
    "signedminus": "Subtract three gate",
    "signedplus": "Add three gate",
}
INVARIANT_RULE = {
    "invarplain": "Equivalent examples",
    "invartied": "Tie equivalent clues",
    "invarreverse": "Tie reversed clues",
}
FACTOR_RULE = {
    "factorboth": "Refit both factors",
    "factorgate": "Refit instruction",
    "factorclue": "Refit clues",
    "factorwrong": "Displace labels",
}
GATED_RULE = {
    "gatedone": "Gate for one",
    "gatedthree": "Gate for three",
    "gatedboth": "Sum of gates",
    "gatedzero": "Remove 24 channels",
    "gatedpack": "Re-encode one block",
}
CONTINUE_WEB = {
    "keepwriting": "Continue after verb",
    "quietwriting": "Quiet continuation control",
    "stopwriting": "Reverse continuation",
    "onesite": "Strongest continuation layer",
}
RESTORE_WEB = {
    "restoreweb": "Restore search layers",
    "quietweb": "Restore quiet layers",
    "loseweb": "Reverse search layers",
}
GUIDED_COMMANDS = {
    "cmdall": "14B all command tokens",
    "cmdstart": "14B first command token",
    "ecmdall": "8B all command tokens",
    "ecmdstart": "8B first command token",
}
LOCAL_COMMANDS = {
    "localcmdall": "Local all command tokens",
    "localcmdstart": "Local first command token",
}
EVIDENCE_SCALES = {
    "borrowweb": "14B using 8B scales",
    "eborrowweb": "8B using 14B scales",
    "plusweb": "14B conditional plus increase",
    "liftweb": "14B common increase",
    "eplusweb": "8B conditional plus increase",
    "eliftweb": "8B common increase",
    "splitweb": "14B conditional web",
    "invertweb": "14B reversed web",
    "lowerweb": "14B lower web",
    "esplitweb": "8B conditional web",
    "einvertweb": "8B reversed web",
    "elowerweb": "8B lower web",
}
REVERSE = {
    "undoearly": "14B restore layer 7 group",
    "undolate": "14B restore layer 25 group",
    "eundoearly": "8B restore layer 7 group",
    "eundolate": "8B restore layer 25 group",
}
PROTECT = {
    "protect": "14B protected subset",
    "open": "14B tool subset",
    "eprotect": "8B protected subset",
    "eopen": "8B tool subset",
}
MONTH = {
    "monthlow": "14B matched layer 8 ×0.75",
    "monthsite": "14B matched layer 23 ×0.75",
    "monthhigh": "14B matched layer 8 ×1.25",
    "emonthlow": "8B matched layer 8 ×0.75",
    "emonthsite": "8B matched layer 23 ×0.75",
    "emonthhigh": "8B matched layer 8 ×1.25",
}
REFIT = {
    "recode": "repack only",
    "refrozen": "fit on intact states",
    "reflow": "fit on repaired states",
}
EXCHANGE = {
    "xpick": "Four selected refits",
    "xquiet": "Four quiet refits",
    "xrepack": "Four selected repacks",
}
UNSWAPPED = {"plainpick": "Four by error alone"}
INDIVIDUAL = {
    "impact": "Individual energy",
    "once": "Individual deletion cost",
    "refresh": "Repeated deletion cost",
    "rawindividual": "Individual energy without refit",
    "sameblock": "Block matched refit",
}
SCALES = {"block": "block scales", "row": "row scales", "shift": "shifted scales"}
WRITERS = {"guide": "14B writer", "partner": "14B other premise", "self": "3B writer"}
RESPONSES = {
    "response": "response fit",
    "flat": "suppress response",
    "opposite": "reverse response",
}
UNDO = {
    "unwind": "14B undo strongest",
    "quietundo": "14B undo quiet",
    "eunwind": "8B undo strongest",
    "equietundo": "8B undo quiet",
}
TRADE = {
    "trade": "14B block gradient",
    "sample": "14B block control",
    "etrade": "8B block gradient",
    "esample": "8B block control",
    "statefit": "14B matched actions",
    "statecontrol": "14B matched random",
    "poolfit": "14B pooled actions",
    "poolcontrol": "14B pooled random",
    "estatefit": "8B matched actions",
    "estatecontrol": "8B matched random",
    "epoolfit": "8B pooled actions",
    "epoolcontrol": "8B pooled random",
    "focusfit": "14B contrast actions",
    "focuscontrol": "14B contrast random",
    "efocusfit": "8B contrast actions",
    "efocuscontrol": "8B contrast random",
}
ANGLE = {
    "angle": "14B unit direction",
    "against": "14B opposite direction",
    "eightangle": "8B unit direction",
    "eightagainst": "8B opposite direction",
}
EIGHT = {
    "eightplain": "8B writer",
    "eightresponse": "8B response fit",
    "eightflat": "8B suppress response",
    "eightopposite": "8B reverse response",
}
FILES = {
    f"track-{n}-{k}": label + ", " + v.lower()
    for n, label in WIDTHS.items()
    for k, v in METHODS.items()
}
FILES.update(
    {
        f"track-{n}-{k}": f"{label}, {v}"
        for n, label in WIDTHS.items()
        for k, v in (
            SCALES
            | REFIT
            | EXCHANGE
            | UNSWAPPED
            | INDIVIDUAL
            | WRITERS
            | RESPONSES
            | EIGHT
            | ANGLE
            | TRADE
            | MONTH
            | REQUEST
            | PROTECT
            | LOCAL_COMMANDS
        ).items()
    }
)
FILES.update({f"track-24-{k}": f"{WIDTHS[24]}, {v}" for k, v in UNDO.items()})
FILES.update(
    {
        f"track-24-{k}": f"{WIDTHS[24]}, {v}"
        for k, v in (
            FINISH
            | WEB
            | REVERSE
            | EVIDENCE_SCALES
            | GUIDED_COMMANDS
            | RESTORE_WEB
            | CONTINUE_WEB
            | GATED_RULE
            | FACTOR_RULE
            | INVARIANT_RULE
            | SIGNED_RULE
            | STRENGTH_RULE
            | CENTER_RULE
        ).items()
    }
)
TOKENS = "d9fd96bc52f5d7b54f1e2210ff7eee848a0779a3e747cf8da4b9621f46c4c530"


def keys(n):
    return [f"track-{n}-{k}" for k in METHODS]


def role(k):
    if k not in FILES:
        raise ValueError("Unknown trajectory")
    _, n, method = k.split("-")
    return int(n), method


def marker(n):
    if n not in WIDTHS:
        raise ValueError("Unknown width")
    return ROOT / f"complete-{n}.json"


def receipt(k):
    n, kind = role(k)
    if kind in GATED_RULE:
        import rule_product

        return rule_product.DONE
    if kind in FACTOR_RULE:
        import rule_factor

        return rule_factor.DONE
    if kind in INVARIANT_RULE:
        import rule_invariant

        return rule_invariant.DONE
    if kind in SIGNED_RULE:
        import rule_signed

        return rule_signed.DONE
    if kind in STRENGTH_RULE:
        import rule_strength

        return rule_strength.DONE
    if kind in CENTER_RULE:
        import rule_center

        return rule_center.DONE
    if kind in CONTINUE_WEB:
        import continue_command

        return continue_command.DONE
    if kind in RESTORE_WEB:
        import restore_web

        return restore_web.DONE
    if kind in INDIVIDUAL:
        import deletion_cost

        return deletion_cost.marker(k)
    if kind in UNSWAPPED:
        import projection_gain

        return projection_gain.marker(n)
    if kind in EXCHANGE:
        import projection_exchange

        return projection_exchange.marker(n)
    if kind in LOCAL_COMMANDS or kind in GUIDED_COMMANDS:
        import command_margin

        return command_margin.marker(command_margin.owner(k))
    if kind in REFIT:
        import projection_refit

        return projection_refit.marker(n)
    if kind in EVIDENCE_SCALES:
        import evidence_scales

        return evidence_scales.marker(evidence_scales.teacher_for(kind))
    if kind in REVERSE:
        import web_reverse

        return web_reverse.marker(web_reverse.teacher_for(kind))
    if kind in WEB:
        import web_exchange

        return web_exchange.DONE
    if kind in PROTECT:
        import preserve_search

        return preserve_search.marker(preserve_search.teacher_for(kind), n)
    if kind in FINISH:
        import request_stop

        return request_stop.marker(request_stop.teacher_for(kind))
    if kind in REQUEST:
        import argument_fit

        return argument_fit.marker(n, argument_fit.teacher_for(kind))
    if kind in MONTH:
        import month_pack

        return month_pack.marker(n, month_pack.guide(kind))
    if kind in UNDO:
        import trade_undo

        return trade_undo.marker(trade_undo.teacher_for(kind))
    if kind in TRADE:
        import block_trade

        return block_trade.marker(n, block_trade.teacher_for(kind))
    if kind in ANGLE:
        import writer_angle

        return writer_angle.marker(n, "8B" if kind.startswith("eight") else "14B")
    if kind in EIGHT:
        import writer_teacher

        return writer_teacher.marker(n)
    if kind in RESPONSES:
        import writer_delta

        return writer_delta.marker(n)
    if kind in WRITERS:
        import writer_distill

        return writer_distill.marker(n)
    if kind in SCALES:
        import packed_gain

        return packed_gain.marker(n)
    return marker(n)


def path(k):
    role(k)
    return ROOT / (k + ".gguf")


def spec(n):
    marker(n)
    cfg = b.spec()
    groups = (b.KEEP - n) * b.f.N * b.f.HIDDEN
    return {
        **cfg,
        "width": n * b.BLOCK,
        "tokens": TOKENS,
        "parameters": cfg["parameters"] - 3 * b.BLOCK * groups,
        "bytes": cfg["bytes"] - groups * (288 + b.f.BLOCK_BYTES),
        "protocol": 1,
    }


def calibration(tok, device):
    import torch

    import paired_stream as p

    # Four pairs per domain and difficulty, both positions in each pair.
    fit = [pair for i, pair in enumerate(p.panels()[0]) if i % 8 < 4]
    encoded = p.s.lessons.encode(tok, [item for pair in fit for item in pair])
    ids, pts, _ = p.batch(encoded, tok.pad_token_id, "cpu")
    sequences = [
        v[: end + 1] for v, end in zip(ids.tolist(), pts[1][64:].tolist(), strict=True)
    ]
    # Verified 120B traces on the training catalog, before each of three decisions.
    source = read(p.f.e.SNAPSHOT)
    demos = p.f.lessons()
    if [int(q["above"]) for q, *_ in demos] != [1, 0] * 12:
        raise ValueError("Different inequality order")
    examples = [p.f.rows(ex, source)[i] for i in (5, 6, 7) for ex in demos]
    tools = p.s.live.pr.tokenize(tok, [(r["system"], r["user"]) for r in examples])[
        "direct"
    ]
    if (
        len(controls := set(map(tuple, tools))) != 72
        or len(sequences) != 64
        or controls & set(map(tuple, sequences))
    ):
        raise ValueError("Changed or duplicate examples")
    points = (
        pts[0].tolist() + list(range(64, 136)),
        pts[1].tolist() + [len(v) - 1 for v in tools],
    )
    signature = digest((sequences, tools, points, [r["gold"] for r in examples]))
    if signature != TOKENS:
        raise ValueError("Changed calibration " + signature)
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device=device) for v in sequences + tools],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    return x, tuple(x.new_tensor(t) for t in points)


def permute():
    # Preserve skill, difficulty, side, decision type and inequality direction.
    return [i // 8 * 8 + (i + 2) % 8 for i in range(128)] + [
        128 + i // 24 * 24 + (i + 2) % 24 for i in range(72)
    ]


def contributions(x, w, block):
    """Compute every packed group's isolated vector at every calibration position."""
    import torch

    m, width = x.shape
    if width % block or w.ndim != 2 or w.shape[1] != width or m == 0:
        raise ValueError("Invalid feed-forward dimensions")
    groups = width // block
    a = x.reshape(m, groups, block).transpose(0, 1)
    c = w.reshape(-1, groups, block).permute(1, 2, 0)
    return torch.bmm(a.float(), c.float())


def select(parts, delta, keep, method, permutation):
    """Minimize the squared residual after subtracting a set of block outputs."""

    if (
        method not in METHODS
        or parts.ndim != 3
        or tuple(parts.shape[1:]) != tuple(delta.shape)
    ):
        raise ValueError("Unmatched positions")
    if method == "rotate":
        if sorted(permutation) != list(range(len(delta))) or any(
            i == j for i, j in enumerate(permutation)
        ):
            raise ValueError("Control needs a derangement")
        delta = delta[permutation]
    vectors = parts.flatten(1)
    gram = (vectors @ vectors.T).double()
    if method != "local":
        gram.diagonal().sub_(2 * (vectors @ delta.flatten()).double())
    # The omitted constant ||delta||² cannot affect the choice of blocks.
    return b.choose(gram.cpu().numpy(), len(parts) - keep)


def gather(weights, drop, block):
    import torch

    x, y, z = weights
    if y.shape != x.shape or z.T.shape != x.shape or x.shape[0] % block:
        raise ValueError("Unmatched projections")
    groups = x.shape[0] // block
    if (
        not drop
        or len(drop) >= groups
        or sorted(set(drop)) != drop
        or drop[0] < 0
        or drop[-1] >= groups
    ):
        raise ValueError("Invalid removal")
    rows = torch.arange(len(x), device=x.device).view(groups, block)
    idx = rows[[i for i in range(groups) if i not in drop]].flatten()
    return x.index_select(0, idx), y.index_select(0, idx), z.index_select(1, idx)


def capture(
    engine,
    batch,
    weights=None,
    reference=None,
    keep=None,
    method=None,
    block=b.BLOCK,
    rotation=None,
):
    """Apply each physical slice before computing the next layer's inputs."""

    x, points = batch
    layers = core.layers_of(engine)
    fitting = reference is not None
    if fitting and (len(weights) != len(layers) or len(reference) != len(layers)):
        raise ValueError("Missing intact reference")
    states, plans, handles, pending = [], [], [], []

    def skip(module, args):
        pending.append(args[0][points].float())

    def cut(module, args):
        i = len(plans)
        if len(pending) != 1 or module is not layers[i].mlp:
            raise ValueError("Unexpected residual order")
        small = args[0][points]
        hidden = module.act_fn(module.gate_proj(small)) * module.up_proj(small)
        parts = contributions(hidden, module.down_proj.weight, block)
        delta = pending.pop() + parts.sum(0) - reference[i].float()
        if i == 0:
            # No earlier intervention exists. Ignore BF16 summation differences.
            delta.zero_()
        ids = select(parts, delta, keep, method, rotation)
        plans.append(ids)
        core.assign(layers[i], gather(weights[i], ids, block))

    def save(module, args, out):
        states.append(out[points])

    try:
        for layer in layers:
            if fitting:
                handles.append(
                    layer.post_attention_layernorm.register_forward_pre_hook(skip)
                )
                handles.append(layer.mlp.register_forward_pre_hook(cut))
            handles.append(layer.register_forward_hook(save))
        core.backbone_of(engine)(input_ids=x, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(layers) or pending or fitting and len(plans) != len(layers):
        raise ValueError("Missing or repeated layer")
    return states, plans


@contextmanager
def rollback(engine):
    originals = core.remember(engine)
    try:
        yield originals
    finally:
        core.restore(engine, originals)


def save_reload(engine, g, k, drops):
    """Verify exact packed survivors and install the decoded file in the working model."""
    import torch

    import card_focus

    n, _ = role(k)
    cfg = spec(n)
    parent = g.GGUFReader(str(b.o.path(b.SOURCE)))
    records = [{k: {"drop": v}} for v in drops]
    sha = b.export(g, parent, cfg, records, k, keep=n, destination=path(k))
    saved = g.GGUFReader(str(path(k)))
    book = {v.name: v for v in saved.tensors}
    for i, layer in enumerate(core.layers_of(engine)):
        mats = tuple(
            card_focus.base.tensors.decode(book[name], "cuda")
            for name in b.f.o.names(i)
        )
        current = (
            layer.mlp.gate_proj.weight,
            layer.mlp.up_proj.weight,
            layer.mlp.down_proj.weight,
        )
        if not all(torch.equal(w, v) for w, v in zip(current, mats, strict=True)):
            raise ValueError("Reloaded block differs")
        core.assign(layer, mats)
    if checksum(path(k)) != sha:
        raise ValueError("Changed file")
    return sha


def paired_energy(actual, reference):
    """Squared contribution of each pair to the numerator and denominator."""
    import torch

    def diff(x):
        return x[::2].float() - x[1::2].float()

    terms = []
    for x, y in zip(actual, reference, strict=True):
        ref = diff(y)
        terms.append(
            torch.stack([(diff(x) - ref).square().sum(1), ref.square().sum(1)])
        )
    return (torch.stack(terms).sum(0) / 2).tolist()


def probe(engine, held, intact):
    import paired_stream as p

    values, paired = {}, {}
    for name, payload in held.items():
        states, scores, _ = p.run_layers(engine, payload)
        n = len(scores)
        target = [x[:n] for x in intact[name][0]]
        error = p.gap([x[:n] for x in states], target)
        energy = p.gap([0 * x for x in target], target)
        values[name] = [*(error / energy).tolist(), *p.metrics(scores)]
        paired[name] = paired_energy([x[:n] for x in states], target)
    return values, paired


def run(n):
    import torch

    import card_focus
    import paired_stream as p
    import stream_balance as bal

    torch.set_num_threads(2)
    cfg = spec(n)
    ROOT.mkdir(parents=True, exist_ok=True)
    if checksum(b.o.path(b.SOURCE)) != cfg["parent"]:
        raise ValueError("Changed source")
    records = {}
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, g):
        fit = calibration(engine.tok, "cuda")
        held = {
            "checked": p.encode(engine)["checked"],
            "direct": bal.direct(engine.tok, "cuda"),
        }
        reference = capture(engine, fit)[0]
        intact = {label: p.run_layers(engine, v)[:2] for label, v in held.items()}
        print("Captured", len(reference), "layers on", fit[0].shape, flush=True)
        for k in keys(n):
            with rollback(engine) as originals:
                states, drops = capture(
                    engine, fit, originals, reference, n, role(k)[1], rotation=permute()
                )
                sha = save_reload(engine, g, k, drops)
                again = capture(engine, fit)[0]
                if not all(
                    torch.equal(a, c) for a, c in zip(states, again, strict=True)
                ):
                    raise ValueError("Physical replay failed")
                tests, paired = probe(engine, held, intact)
                records[k] = {
                    "drop": drops,
                    "sha256": sha,
                    "tests": tests,
                    "paired": paired,
                }
                print(k, records[k]["tests"], flush=True)
            if not torch.equal(
                p.run_layers(engine, held["checked"])[1], intact["checked"][1]
            ):
                raise ValueError("Failed to restore intact decisions")
    if spec(n) != cfg:
        raise ValueError("Changed source configuration")
    validate(cfg, n, records)
    write(marker(n), {"config": cfg, "records": records, "digest": digest(records)})
    checked(keys(n)[0])


def validate(cfg, n, records):
    if set(records) != set(keys(n)) or len(
        {v["sha256"] for v in records.values()}
    ) != len(METHODS):
        raise ValueError("Missing or identical deployments")
    for k, entry in records.items():
        drop = entry["drop"]
        if len(drop) != b.f.N or any(
            len(v) != b.COUNT - n
            or sorted(set(v)) != v
            or v[0] < 0
            or v[-1] != b.COUNT - 1
            for v in drop
        ):
            raise ValueError("Invalid cut")
        if drop[0] != records[keys(n)[0]]["drop"][0]:
            raise ValueError("Interventions differ before first cut")
        tests = entry["tests"]
        if set(tests) != {"checked", "direct"}:
            raise ValueError("Missing probes")
        for key, limit in (("checked", 32), ("direct", 64)):
            mean, change, margin, ok, both = tests[key]
            loss, energy = entry["paired"][key]
            if (
                len(loss) != limit
                or len(energy) != limit
                or not all(math.isfinite(v) and v >= 0 for v in loss + energy)
                or sum(energy) <= 0
                or not math.isclose(
                    change, math.sqrt(sum(loss) / sum(energy)), rel_tol=1e-5
                )
                or energy != records[keys(n)[0]]["paired"][key][1]
            ):
                raise ValueError("Invalid paired error contributions")
            if (
                not all(map(math.isfinite, (mean, change, margin)))
                or min(mean, change) <= 0
                or not 0 <= both <= limit
                or not 2 * both <= ok <= limit + both
            ):
                raise ValueError("Invalid probe")
        expected = {
            **cfg,
            "format": k,
            "sha256": entry["sha256"],
            "plan": digest([{k: {"drop": v}} for v in drop]),
        }
        if (
            read(path(k).with_suffix(".json")) != expected
            or path(k).stat().st_size != cfg["bytes"]
        ):
            raise ValueError("Invalid deployment manifest")


def checked(k):
    n, kind = role(k)
    if kind in GATED_RULE:
        import rule_product

        return rule_product.checked(k)
    if kind in FACTOR_RULE:
        import rule_factor

        return rule_factor.checked(k)
    if kind in INVARIANT_RULE:
        import rule_invariant

        return rule_invariant.checked(k)
    if kind in SIGNED_RULE:
        import rule_signed

        return rule_signed.checked(k)
    if kind in STRENGTH_RULE:
        import rule_strength

        return rule_strength.checked(k)
    if kind in CENTER_RULE:
        import rule_center

        return rule_center.checked(k)
    if kind in CONTINUE_WEB:
        import continue_command

        return continue_command.checked(k)
    if kind in RESTORE_WEB:
        import restore_web

        return restore_web.checked(k)
    if kind in INDIVIDUAL:
        import deletion_cost

        return deletion_cost.checked(k)
    if kind in UNSWAPPED:
        import projection_gain

        return projection_gain.checked(n)
    if kind in EXCHANGE:
        import projection_exchange

        return projection_exchange.checked(k)
    if kind in LOCAL_COMMANDS or kind in GUIDED_COMMANDS:
        import command_margin

        return command_margin.checked(k)
    if kind in REFIT:
        import projection_refit

        return projection_refit.checked(k)
    if kind in EVIDENCE_SCALES:
        import evidence_scales

        return evidence_scales.checked(k)
    if kind in REVERSE:
        import web_reverse

        return web_reverse.checked(k)
    if kind in WEB:
        import web_exchange

        return web_exchange.checked(k)
    if kind in PROTECT:
        import preserve_search

        return preserve_search.checked(k)
    if kind in FINISH:
        import request_stop

        return request_stop.checked(k)
    if kind in REQUEST:
        import argument_fit

        return argument_fit.checked(k)
    if kind in MONTH:
        import month_pack

        return month_pack.checked(k)
    if kind in UNDO:
        import trade_undo

        return trade_undo.checked(k)
    if kind in TRADE:
        import block_trade

        return block_trade.checked(k)
    if kind in ANGLE:
        import writer_angle

        return writer_angle.checked(k)
    if kind in EIGHT:
        import writer_teacher

        return writer_teacher.checked(k)
    if kind in RESPONSES:
        import writer_delta

        return writer_delta.checked(k)
    if kind in WRITERS:
        import writer_distill

        return writer_distill.checked(k)
    if kind in SCALES:
        import packed_gain

        return packed_gain.checked(k)
    doc = read(marker(n))
    cfg = spec(n)
    if doc["config"] != cfg or doc["digest"] != digest(doc["records"]):
        raise ValueError("Inconsistent intervention")
    validate(cfg, n, doc["records"])
    return {**cfg, **doc["records"][k]}


def job(n):
    from campaign import Work

    return Work(
        f"trajectory-{n}",
        marker(n),
        ("./torch-run", "trajectory_cut.py", str(n)),
        (b.DONE,),
    )


def contrast(left, right):
    """Compare norms with identical resamples within skill and difficulty."""
    control, energy = left
    matched, target = right
    n = len(matched)
    if (
        n not in (32, 64)
        or len(control) != n
        or len(energy) != n
        or target != energy
        or min(energy) <= 0
    ):
        raise ValueError("Cannot resample unmatched pairs")

    def effect(ids):
        denom = math.sqrt(sum(energy[i] for i in ids))
        return (
            math.sqrt(sum(control[i] for i in ids))
            - math.sqrt(sum(matched[i] for i in ids))
        ) / denom

    chunk = n // 8
    rng = random.Random(861724)
    changes = sorted(
        effect([i // chunk * chunk + rng.randrange(chunk) for i in range(n)])
        for _ in range(2000)
    )
    return [
        sum(a > c for a, c in zip(control, matched, strict=True)),
        effect(range(n)),
        changes[49],
        changes[1949],
    ]


def teacher_counts(teacher, control, matched):
    from paired_stream import gain_interval

    pairs, wins, groups = teacher
    families = {k: set(v) & pairs for k, v in groups.items() if set(v) & pairs}
    if set().union(*families.values()) != pairs:
        raise ValueError("Missing teacher successes")
    base, after = pairs & control[0], pairs & matched[0]
    lo, hi = gain_interval(families, base, after)
    return [
        len(after - base),
        len(base - after),
        f"{len(after) - len(base):+d}",
        f"{lo:+d} to {hi:+d}",
        len(wins & (matched[1] - control[1])),
        len(wins & (control[1] - matched[1])),
    ]


def shared_changes(teacher, reference, block, single):
    base = teacher & reference
    first, second = teacher & block, teacher & single
    return [
        len((first & second) - base),
        len(base - first - second),
        len(first ^ second),
        len(base & first & second),
        len(teacher - base - first - second),
    ]


def retention(*, scales=False):
    import layer_reserve as z
    import work_repeat as r

    rows, overlaps = [], []

    def repeat(k):
        score = r.checked(k)
        return score["pairs"], score["wins"], score["groups"]

    for label, done, get in (
        ("Main", z.marker, z.checked),
        ("Repeat", r.marker, repeat),
    ):
        if not done("teacher").is_file():
            continue
        teacher = get("teacher")[:3]
        for n, size in WIDTHS.items():
            match, local, rotate = keys(n)
            comparisons = {match: (local, rotate, z.t.BASE, z.t.INTACT)}
            if scales:
                import packed_gain

                match, single, shifted = packed_gain.keys(n)
                comparisons = {
                    match: (local, single, shifted),
                    single: (local, shifted),
                    shifted: (local,),
                }
                if all(done(k).is_file() for k in (local, match, single)):
                    overlaps.append(
                        row(
                            label,
                            size,
                            *shared_changes(
                                teacher[0], get(local)[0], get(match)[0], get(single)[0]
                            ),
                        )
                    )
            for target, controls in comparisons.items():
                if not done(target).is_file():
                    continue
                edited = get(target)
                for control in controls:
                    if done(control).is_file():
                        rows.append(
                            row(
                                label,
                                z.FILES[target] if scales else size,
                                z.FILES[control],
                                *teacher_counts(teacher, get(control), edited),
                            )
                        )
    if not rows:
        return []
    subject = "scale edit" if scales else "matched cut"
    lines = [
        f"For each panel consider only the pairs and games solved by the 120B teacher. Compare the {subject} with each reference on identical problems. The main panel contains 95 teacher pairs and 24 teacher game wins. The repeat contains 48 and 12. The 95% interval resamples whole teacher successes within each task family, with exact bootstrap probabilities. It covers variation among these tasks at fixed teacher success counts.",
        "",
        f"| Panel | {subject.capitalize()} | Reference | Pairs gained | Lost | Net | Interval | Games gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if overlaps:
        lines += [
            "Compare the block and row fits with the unedited local cut on teacher successes. Shared gains and losses require both fits to change the same pair. Only one changed counts pairs on which the fits disagree. The two fits share training data and a parent file.",
            "",
            "| Panel | Size | Shared gains | Shared losses | Only one changed | Always right | Always missed |",
            "|---|---|---:|---:|---:|---:|---:|",
            *overlaps,
            "",
        ]
    return lines


def report():
    import gate_trial as gate
    import layer_reserve as z

    diagnostics, behavior, comparisons = [], [], []
    for n, label in WIDTHS.items():
        if not marker(n).is_file():
            continue
        matched = checked(keys(n)[0])
        for k in keys(n):
            data = checked(k)
            switched = sum(
                len(set(a) - set(c))
                for a, c in zip(matched["drop"], data["drop"], strict=True)
            )
            d, w = (data["tests"][s] for s in ("direct", "checked"))
            if k != keys(n)[0]:
                for key, name, size in (
                    ("checked", "Work", 32),
                    ("direct", "Direct", 64),
                ):
                    count, point, low, high = contrast(
                        data["paired"][key], matched["paired"][key]
                    )
                    comparisons.append(
                        row(
                            label,
                            name,
                            METHODS[role(k)[1]],
                            f"{count}/{size}",
                            f"{point:+.4f}",
                            f"{low:+.4f} to {high:+.4f}",
                        )
                    )
            diagnostics.append(
                row(
                    label,
                    METHODS[role(k)[1]],
                    f"{data['parameters']:,}",
                    f"{data['bytes']:,}",
                    switched,
                    f"{w[1]:.4f}",
                    w[4],
                    f"{d[1]:.4f}",
                    d[4],
                )
            )
    if not diagnostics:
        return []
    teacher = z.checked("teacher")
    for k, name in {z.t.INTACT: "Intact", z.t.BASE: "Earlier cut", **FILES}.items():
        values = ["–"] * 6
        if z.marker(k).is_file():
            hits, games, _, secs, mem = z.checked(k)
            values = [
                len(hits),
                len(hits & teacher[0]),
                len(teacher[0] - hits),
                len(games),
                f"{mem:,.1f}",
                f"{secs:.1f}",
            ]
        tools = ["–"] * 3
        if gate.marker(k, "direct").is_file():
            scores = gate.checked(k, "direct")[0]
            tools = [len(scores[s]) for s in ("first", "minimal", "reading")]
        if any(v != "–" for v in values + tools):
            behavior.append(row(name, *values, *tools))
    return [
        "### Can choosing removals on the current residual preserve more reasoning?",
        "",
        "Each [physical cut](ACTIVATIONS.md#can-removing-channels-correct-an-earlier-error) uses the same packed parent, training examples and block budget within a size. All earlier slices are active when we score a layer. Matched uses the error that would remain with the entire current layer in place. Local ignores that error. Rotated substitutes the error from a different training example of the same kind. Swaps counts blocks changed relative to Matched. Every surviving code was verified after export.",
        "",
        "Work and Direct divide the norm of the error in the response to a changed premise by the intact response norm. Work measures the state just before calculation. Checked supplies verified calculations. The separate Direct panel uses evaluation wording. Both token tests supply the answer prefix common to both outcomes. A correct pair requires the first distinguishing token on both questions.",
        "",
        "| Width | Choice | Parameters | Bytes | Swaps | Work error | Checked /32 | Direct error | Direct /64 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *diagnostics,
        "",
        "Count how often the matched cut reduced change error on a whole pair. Reduction subtracts its pooled error from the control's. A positive value favors matching. The descriptive 95% interval uses 2,000 draws with replacement within each skill and difficulty, keeping the two interventions and both questions together.",
        "",
        "| Width | Panel | Control | Pairs improved | Reduction | Interval |",
        "|---|---|---|---:|---:|---:|",
        *comparisons,
        "",
        "The independent runtime uses 768 tokens for each question and game turn. The 120B teacher solved 95 pairs and won all 24 games. The last three columns use the second tool catalog with 24 tokens per turn. The teacher made 29 correct first requests, completed 20 tasks and passed 15 reading controls at that budget. A dash means a trial is pending.",
        "",
        "| Deployment | Pairs /112 | Kept /95 | Missed | Games /24 | GPU MiB | Batched seconds | First /120 | Complete /120 | Reading /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *behavior,
        "",
        *retention(),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=WIDTHS)
    run(parser.parse_args().width)
