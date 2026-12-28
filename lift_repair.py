"""Align a rank-eight lookup update on the intact model while protecting reading."""

from contextlib import nullcontext

import lift_intact as base
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

p, b = base.p, base.bridge
s, e = p.s, p.e
ROOT = base.ROOT / "repair"
DONE = ROOT / "complete.json"
FILES = {
    "repair-align": "Intact, align and protect",
    "repair-keep": "Intact, preserve lookup",
    "repair-open": "Intact, align only",
    "repair-flip": "Intact, exchanged targets",
}
PRIMARY = ("repair-align", "repair-keep")
RIDGE = 0.02
CONDITIONS = ("catalog", "both", "web", "read")
LIFT, CUT = "lift-mapped", "guard-strong"


def path(k):
    if k not in FILES:
        raise ValueError("Unknown intervention")
    return ROOT / (k + ".gguf")


def panels():
    import transfer_trial as t

    names = list(e.task.TOPICS)
    if len(set(names)) != 12 or set(names) & set(t.book.TOPICS):
        raise ValueError("Repeated catalog names")
    cat = read(e.SNAPSHOT)
    e.signature(cat)
    questions = {(q["name"], q["above"], q["need"]): q for q in e.questions()}
    data = []
    for group in (names[:8], names[8:]):
        prompts = []
        for condition in CONDITIONS:
            for name in group:
                for high in (True, False):
                    q = questions[name, high, condition]
                    prompts.append(e.prompt(q, [], cat))
        data.append(prompts)
    guards = p.guards()
    overlap = {(v["system"], v["user"]) for v in guards[1]}
    if len(set(data[0] + data[1]) - overlap) != 96:
        raise ValueError("Repeated input")
    return (*data, guards)


def config():
    return {
        "version": 1,
        "source": base.config(),
        "parent": base.checked()[LIFT],
        "penalty": RIDGE,
        "examples": digest(panels()),
        "conditions": list(CONDITIONS),
        "arms": list(FILES),
    }


def encoded(tok, prompts):
    return [
        s.n.transfer.encode(tok, {"system": system, "user": prompt, "gold": ""})[0]
        for system, prompt in prompts
    ]


def solve(a, x, read_x, guards, target, arm):
    """Return a new input factor. Each equation has a unit-length input."""
    import torch

    path(arm)
    if (
        len(x) != 3 * len(read_x)
        or len(x) == 0
        or target.shape != (len(x), len(a))
        or any(t.ndim != 2 or t.shape[1] != a.shape[1] for t in (x, read_x, guards))
    ):
        raise ValueError("Invalid matched examples")
    original = a.float()
    desired = x.float() @ original.T if arm == "repair-keep" else target.float()
    examples = x.float()
    if arm != "repair-open":
        examples = torch.cat([examples, read_x.float(), guards.float()])
        desired = torch.cat(
            [desired, desired.new_zeros(len(read_x) + len(guards), len(a))]
        )
        if arm == "repair-flip":
            n = len(read_x)
            desired[3 * n : 4 * n] = desired[:n].clone()
            desired[:n] = 0
    scale = examples.norm(dim=1, keepdim=True)
    if not torch.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("Invalid calibration")
    z = examples / scale
    rhs = desired / scale - z @ original.T
    gram = z @ z.T
    gram.diagonal().add_(RIDGE)
    update = torch.linalg.solve(gram, rhs).T @ z
    out = (original + update).to(a)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite adapter")
    return out


def choices(engine, tokens, params=None):
    """First-token decision only. A correct action still requires valid arguments."""
    import torch

    logits = []
    with s.d.install(engine, params) if params is not None else nullcontext():
        for j in range(0, len(tokens), 16):
            seqs = [(ids, [2]) for ids in tokens[j : j + 16]]
            ids, (_, ends, _) = s.n.transfer.batch(
                seqs, engine.tok.pad_token_id, "cuda"
            )
            logits.append(s.n.base.s.last(engine, (ids, ends)))
    return torch.cat(logits).argmax(1).tolist()


def summary(tokens, answer_tokens):
    if len(tokens) != 32 or not answer_tokens:
        raise ValueError("Invalid decision panel")
    sets = (p.h.FACT, p.h.FACT, p.h.WEB, answer_tokens)
    hits = [
        [token in group for token in tokens[8 * j : 8 * (j + 1)]]
        for j, group in enumerate(sets)
    ]
    return [*(sum(v) for v in hits), sum(all(row) for row in zip(*hits, strict=True))]


def make_edits(lifted, src, x, y):
    import torch

    edits = {}
    for k in FILES:
        pairs = []
        stats = []
        for i, (a, b_out) in enumerate(lifted):
            reading, guard = src[i][:16], src[i][16:]
            m = solve(a, x[i], reading, guard, y[i], k)
            pairs.append((m, b_out))

            def ratio(z, v):
                if v.norm() == 0:
                    raise ValueError("Zero normalization")
                return float((z.norm() / v.norm()).square())

            stats.append(
                [
                    ratio(x[i] @ m.float().T - y[i], y[i]),
                    ratio(reading @ m.float().T, reading @ a.float().T),
                    ratio(guard @ m.float().T, guard @ a.float().T),
                ]
            )
        edits[k] = (pairs, torch.tensor(stats).mean(0).tolist())
    return edits


def run():
    import torch

    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    train, held, guards = panels()
    sites = list(range(base.cut.f.N))
    data = {"edits": {}, "choices": {}}
    with torch.no_grad(), s.card_focus.deployed(base.DONOR) as (engine, g):
        inputs = encoded(engine.tok, train)
        test = encoded(engine.tok, held)
        original = b.load_adapter(
            g, p.path(CUT), cfg["source"]["adapters"][CUT], base.cut.WIDTH
        )
        with s.d.install(engine, original):
            donor = p.capture(engine, inputs[:48], sites)
        target = {i: donor[i] @ original[i][0].float().T for i in sites}
        data["choices"][CUT] = choices(engine, test, original)
    del engine, original, donor
    torch.cuda.empty_cache()
    with torch.no_grad(), s.card_focus.deployed(base.RECIPIENT) as (engine, g):
        if inputs + test != encoded(engine.tok, train + held):
            raise ValueError("Changed tokenizer")
        answer_tokens = {
            engine.tok.encode(v, add_special_tokens=False)[0]
            for v in (" YES", " NO", "YES", "NO")
        }
        if answer_tokens.intersection((*p.h.FACT, *p.h.WEB)):
            raise ValueError("Ambiguous first token")
        extra = p.encode(engine.tok, guards)
        if len(extra) != 256 or set(map(tuple, extra)) & set(map(tuple, inputs + test)):
            raise ValueError("Bad guard positions")
        lifted = b.load_adapter(g, base.path(LIFT), cfg["parent"]["sha256"], base.WIDTH)
        data["choices"][base.RECIPIENT] = choices(engine, test)
        data["choices"][LIFT] = choices(engine, test, lifted)
        protected = p.capture(engine, inputs[48:] + extra, sites)
        with s.d.install(engine, lifted):
            active = p.capture(engine, inputs[:48], sites)
        for k, (pairs, err) in make_edits(lifted, protected, active, target).items():
            before = choices(engine, test, pairs)
            fresh = s.d.export(g, path(k), pairs)
            after = choices(engine, test, fresh)
            if before != after:
                raise ValueError("Changed after reload")
            data["choices"][k] = after
            data["edits"][k] = {
                "sha256": checksum(path(k)),
                "bytes": path(k).stat().st_size,
                "residual": err,
            }
            print(k, summary(after, answer_tokens), flush=True)
        if (
            choices(engine, test) != data["choices"][base.RECIPIENT]
            or choices(engine, test, lifted) != data["choices"][LIFT]
        ):
            raise ValueError("Failed rollback")
        data["answers"] = sorted(answer_tokens)
        data["tokens"] = digest((inputs, test, extra))
    validate(data, cfg)
    if config() != cfg:
        raise ValueError("Different input files")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(data, cfg):
    edits = data["edits"]
    if set(edits) != set(FILES) or set(data["choices"]) != set(FILES) | {
        LIFT,
        CUT,
        base.RECIPIENT,
    }:
        raise ValueError("Missing result")
    if (
        len({r["sha256"] for r in edits.values()} | {cfg["parent"]["sha256"]})
        != len(FILES) + 1
    ):
        raise ValueError("Duplicate file")
    for k, entry in edits.items():
        if (
            entry["bytes"] != cfg["parent"]["bytes"]
            or path(k).stat().st_size != entry["bytes"]
            or checksum(path(k)) != entry["sha256"]
            or len(entry["residual"]) != 3
            or not all(0 <= x < 1e6 for x in entry["residual"])
        ):
            raise ValueError("Invalid repair")
    for tokens in data["choices"].values():
        summary(tokens, data["answers"])


def checked():
    rec = read(DONE)
    if rec["config"] != config() or rec["digest"] != digest(rec["data"]):
        raise ValueError("Changed alignment")
    validate(rec["data"], rec["config"])
    return rec["data"]


def report():
    if not DONE.is_file():
        return []
    from followups import row

    data = checked()
    lines = [
        "### Can the adapter preserve the reading decision?",
        "",
        "We [refit the input factors at fixed rank](ACTIVATIONS.md#can-the-lifted-adapter-distinguish-a-lookup-from-reading) on eight training exhibits. All four updates occupy the same space as the lifted file. The four remaining exhibits come from the same training catalog. They were held out of this refit only. Counts below require the correct first action type. An answer token earns credit for choosing to answer even when its verdict is wrong. A correct type does not ensure the right name, date or final decision. All four counts questions that start correctly under every evidence condition.",
        "",
        "| Model | Card missing /8 | Both missing /8 | Observation missing /8 | Both supplied /8 | All four /8 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, title in {
        base.RECIPIENT: "Intact",
        CUT: "Cut, mapped",
        LIFT: "Intact, lifted",
        **FILES,
    }.items():
        lines.append(row(title, *summary(data["choices"][k], data["answers"])))
    lines += [
        "",
        "Training diagnostics use the cached inputs before the refit. Lookup error measures the squared distance to the cut model's eight adapter coefficients relative to their squared length. The other columns measure how much of the lifted adapter's squared response remains where the intact behavior was to be protected. Each column averages ratios over 26 layers. Smaller is closer to each training target for the aligned, protected fit. Autonomous MCP tests above use different exhibits.",
        "",
        "| Model | Lookup error | Reading response | Other protected responses |",
        "|---|---:|---:|---:|",
    ]
    for k, title in FILES.items():
        lines.append(row(title, *(f"{n:.3f}" for n in data["edits"][k]["residual"])))
    return [*lines, ""]


def job():
    from campaign import Work

    return Work(
        "lift-repair", DONE, ("./torch-run", "lift_repair.py"), (base.DONE, e.SNAPSHOT)
    )


if __name__ == "__main__":
    run()
