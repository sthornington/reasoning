"""Cross final-layer features between otherwise identical short and long instructions."""

import math
from contextlib import ExitStack, contextmanager

import rule_deliberation as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = d.t
m = t.m
ROOT = d.ROOT / "guidance"
DONE = ROOT / "swap.json"
GROUP = 12
PATHS = {"gate": (0,), "up": (1,), "both": (0, 1)}
ARMS = {
    f"{label}-{kind}": (paths, flip)
    for label, paths in PATHS.items()
    for kind, flip in (("matched", False), ("opposite", True))
}
ARMS["nearby"] = ((0, 1), False)
FORMS = ("brief", "extended")


def job():
    from campaign import Work

    return Work(
        "rule-guidance",
        DONE,
        ("./torch-run", "rule_guidance.py"),
        (t.DONE, *(p.INPUTS for p in t.PANELS.values())),
    )


def prompts(panel):
    return panel_prompts(t.PANELS[panel])


def panel_prompts(bench):
    groups = bench.verified(read(bench.INPUTS))
    qs = bench.questions()
    names = m.identities(qs)
    inputs = []
    for i, q in enumerate(qs):
        key = (m.r.live.DIRECT, q.prompt)
        a = groups[24][key]
        b = groups[768][key] + d.reserve.END
        if (
            a[-4:] != [34, 35, 6566, 1058]
            or a[15:18] != [1046, 18, 3]
            or a[:15] != b[:15]
            or b[137:] != a[16:]
            or len(b) != len(a) + 121
            or len(b) > 360
            or qs[i ^ 1].uid[:-1] != q.uid[:-1]
            or names[i][:2] != names[i ^ 1][:2][::-1]
        ):
            raise ValueError("Mismatch between instruction conditions")
        inputs.append((a, b, names[i]))
    if len(inputs) != 144 or len({tuple(x[1][15:137]) for x in inputs}) != 1:
        raise ValueError("Missing or varying system prefix")
    return inputs


def nearby(ids):
    if (
        len(ids) != 24
        or ids != sorted(set(ids))
        or min(ids) < 0
        or max(ids) >= m.p.WIDTH
    ):
        raise ValueError("Unexpected selection")
    used = set(ids)
    out = []
    for i in ids:
        for hop in range(1, m.p.WIDTH):
            j = (i + hop) % m.p.WIDTH
            if j not in used:
                used.add(j)
                out.append(j)
                break
    return sorted(out)


def config():
    cfg, ids = m.config()
    return {
        "version": 1,
        "model": cfg["signed_source"],
        "selection": ids,
        "nearby": nearby(ids),
        "group": GROUP,
        "arms": list(ARMS),
        "prompts": {k: digest(prompts(k)) for k in t.PANELS},
    }


def payload(tok, examples, device="cuda"):
    import torch

    seqs = [p[k] for k in range(2) for p in examples]
    if len(seqs) != 2 * GROUP:
        raise ValueError("Wrong number of changes")
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p, device=device) for p in seqs],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    pos = (
        torch.arange(len(seqs), device=device),
        tokens.new_tensor([len(p) - 1 for p in seqs]),
    )
    names = [tok.encode(" " + name, add_special_tokens=False)[0] for name in m.r.NAMES]
    if len(set(names)) != len(names):
        raise ValueError("Ambiguous first token")
    candidates = tokens.new_tensor(names)[
        tokens.new_tensor([x[2] for x in examples] * 2)
    ]
    return (tokens, pos), candidates


def donors(rows, flip):
    return ((rows + GROUP) % (2 * GROUP)) ^ int(flip)


def intervene(pos, selected, branch, swap=None, take=None):
    def exchange(layer, args, out):
        original = out[pos]
        update = original.clone()
        if swap is not None:
            update[:, swap] = original[take][:, swap]
        if branch == 1:
            update[:, selected] *= 2
        y = out.clone()
        y[pos] = update
        return y

    return exchange


def measure(head, hidden, candidates):
    scores = head(hidden).float()
    if not scores.isfinite().all():
        raise ValueError("Invalid logits")
    values = scores.gather(1, candidates)
    winner = scores.argmax(-1)
    return [
        list(z)
        for z in zip(
            (winner == candidates[:, 0]).int().tolist(),
            (winner == candidates[:, 1]).int().tolist(),
            (values[:, 0] - values[:, 1]).tolist(),
            (values[:, 0] - values[:, 1:].max(-1).values).tolist(),
            strict=True,
        )
    ]


def exchange(engine, body, batch, cfg):
    import torch

    inputs, candidates = batch
    pos = inputs[1]
    selected = cfg["selection"]
    mlp = body.layers[m.p.LAYER].mlp
    cache, original = m.s.x.trace(body, inputs)

    def replay():
        return m.s.x.suffix(body, cache, pos, m.p.LAYER)

    if not torch.equal(replay(), original):
        raise ValueError("Changed layer input")

    def run(paths, ids, take):
        with ExitStack() as hooks:
            for branch, module in enumerate((mlp.gate_proj, mlp.up_proj)):
                fn = intervene(
                    pos, selected, branch, ids if branch in paths else None, take
                )
                hooks.callback(module.register_forward_hook(fn).remove)
            return replay()

    def score(hidden):
        return measure(engine.model.lm_head, hidden, candidates)

    base = run((), selected, None)
    if not torch.equal(base, run((0, 1), selected, pos[0])):
        raise ValueError("A self replacement changed output")
    results = {"original": score(original), "double": score(base)}
    for key, (paths, flip) in ARMS.items():
        ids = cfg["nearby"] if key == "nearby" else selected
        results[key] = score(run(paths, ids, donors(pos[0], flip)))
    if not torch.equal(original, replay()) or not torch.equal(
        original, m.s.x.forward(body, inputs)
    ):
        raise ValueError("Failed unedited replay")
    return results


@contextmanager
def model():
    import torch

    import bit_tensors
    import card_focus

    torch.set_num_threads(2)
    cfg, _ = m.config()

    def check():
        m.s.check_files(cfg)
        if checksum(m.t.path(m.BASE)) != cfg["signed_source"]:
            raise ValueError("Wrong signed model")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(m.t.b.SOURCE) as (engine, gg),
        m.s.recipient(engine, gg) as body,
    ):
        source = gg.GGUFReader(str(m.t.path(m.BASE)))
        weights = tuple(bit_tensors.decode(v, "cuda") for v in m.p.values(source))
        m.t.core.assign(body.layers[m.p.LAYER], weights)
        yield engine, body, gg
    check()


def validate(data, panels=t.PANELS):
    if set(data) != set(panels):
        raise ValueError("Incomplete panels")
    for panel in data.values():
        if set(panel) != set(FORMS):
            raise ValueError("Incomplete comparison")
        for form in panel.values():
            if set(form) != {"original", "double", *ARMS}:
                raise ValueError("Incomplete controls")
            for rows in form.values():
                if len(rows) != 144 or any(
                    a not in (0, 1)
                    or b not in (0, 1)
                    or a + b > 1
                    or not math.isfinite(c)
                    or not math.isfinite(e)
                    or e > c
                    or (a and e < 0)
                    or (b and c > 0)
                    for a, b, c, e in rows
                ):
                    raise ValueError("Inconsistent scores")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed guidance inputs or measurements")
    validate(doc["data"])
    return doc["data"]


def run():
    cfg = config()
    data = {}
    with model() as (engine, body, _):
        for panel in t.PANELS:
            inputs = prompts(panel)
            data[panel] = {k: {} for k in FORMS}
            for i in range(0, len(inputs), GROUP):
                rows = exchange(
                    engine, body, payload(engine.tok, inputs[i : i + GROUP]), cfg
                )
                for arm, results in rows.items():
                    for j, k in enumerate(FORMS):
                        data[panel][k].setdefault(arm, []).extend(
                            results[j * GROUP : (j + 1) * GROUP]
                        )
            print(
                panel,
                {
                    k: [sum(v[0] for v in doc[arm]) for arm in doc]
                    for k, doc in data[panel].items()
                },
                flush=True,
            )
    validate(data)
    if cfg != config():
        raise ValueError("Changed model or panels")
    ROOT.mkdir(parents=True, exist_ok=True)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
