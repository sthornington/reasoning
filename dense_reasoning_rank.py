"""Rank gated channels by their influence on a change in a larger teacher's decision."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_budget as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
p, q, ref = b.test.p, b.q, b.ref
TUNE, VERIFY, REPEAT = PANELS = ("tune", "verify", "repeat")
ROOT = b.ROOT / "precision"
DONE = ROOT / "ranking.json"
SCORES = ROOT / "scores.bin"
SITES = (4, 11, 18, 24)
DEPTH, WIDTH = 26, 9216
BATCH = 8
ACTIVE = WIDTH // 16
ORDER = ("sensitive", "quiet", "energy", "random")
SEED = 2501702


def reference(panel):
    if panel == TUNE:
        return q.panel(), ref
    if panel == VERIFY:
        return p.panel(p.FRESH), p.reference(p.FRESH)
    if panel == REPEAT:
        other = b.test.a.r
        return other.panel(other.FIRST), other.reference(other.FIRST)
    raise ValueError("Unknown panel")


def decisions(cases, opening, follow):
    replies = dict(
        zip(q.first(cases) + q.advance(cases, opening), opening + follow, strict=True)
    )
    out = []
    for a, c in zip(cases[::2], cases[1::2], strict=True):
        if (a.skill, a.pair) != (c.skill, c.pair) or (a.version, c.version) != (0, 1):
            raise ValueError("Different families")
        pair = []
        for v in (a, c):
            key = q.follow(v) if v.move else (v.system, v.user)
            text, _, done = replies.get(key, ("", 0, False))
            choices = (
                ("A", "B")
                if v.skill == q.PLAY
                else ("YES", "NO", "UNKNOWN")
                if v.skill in (q.READ, q.SEARCH)
                else ("YES", "NO")
            )
            if done and text.strip() in choices:
                pair.append((key, text.strip()))
        if len(pair) == 2 and pair[0][1] != pair[1][1]:
            out.append((a.skill, pair))
    return out


@cache
def pairs(panel):
    cases, m = reference(panel)
    _, opening, follow, _ = m.checked(b.LONG)
    rows = decisions(cases, opening, follow)
    if panel == TUNE:
        return rows
    # The same number from each represented skill, with no selection by the student.
    return [v for k in q.SKILLS for v in [r for r in rows if r[0] == k][:4]]


@cache
def config():
    sources = [set(p.all_requests(reference(s)[0])) for s in PANELS]
    holdout = {k for form in b.FORMS for k in b.test.cohort().requests(form)}
    if len(set.union(holdout, *sources)) != len(holdout) + sum(map(len, sources)):
        raise ValueError("Overlapping teacher and student trials")
    return {
        "scripts": [
            checksum(k)
            for k in (SCRIPT, b.SCRIPT, q.SCRIPT, ref.SCRIPT, Path(b.infer.__file__))
        ],
        "source": b.SOURCES[b.SMALL],
        "teacher": [read(reference(s)[1].marker(b.LONG))["digest"] for s in PANELS],
        "pairs": [digest(pairs(s)) for s in PANELS],
        "sites": list(SITES),
        "size": [DEPTH, WIDTH],
        "changed": ACTIVE,
        "batch": BATCH,
        "seed": SEED,
    }


def batch(engine, rows):
    import torch

    prompts = []
    ids = []
    for _, pair in rows:
        for (system, user), answer in pair:
            text = engine.tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            prefix = text + "[THINK][/THINK]Response:"
            base = engine.tok.encode(prefix, add_special_tokens=False)
            target = engine.tok.encode(prefix + " " + answer, add_special_tokens=False)
            if target[: len(base)] != base or len(target) != len(base) + 1:
                raise ValueError("Expected a single action token")
            prompts.append(prefix)
            ids.append(target[-1])
    if any(a == c for a, c in zip(ids[::2], ids[1::2], strict=True)):
        raise ValueError("Collapsed alternatives")
    packed = engine.tok(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to("cuda")
    return packed, torch.tensor(ids, device="cuda")


def network(engine):
    return engine.model.model.language_model


def evaluate(engine, inputs, trace=False):
    # Opposite answer rows on the two sides cancel any fixed preference for either token.
    data, ids = inputs
    model = network(engine)
    x = model.embed_tokens(data.input_ids).detach().requires_grad_(trace)
    h = (
        model(inputs_embeds=x, attention_mask=data.attention_mask, use_cache=False)
        .last_hidden_state[:, -1]
        .float()
    )
    weights = engine.model.lm_head.weight.index_select(0, ids).float()
    rival = weights.view(-1, 2, h.shape[-1]).flip(1).reshape_as(weights)
    return ((weights - rival) * h).sum(-1).view(-1, 2).mean(1)


def rank(engine):
    import torch

    model = network(engine)
    scores = torch.zeros((2, DEPTH, WIDTH), device="cuda")
    if len(model.layers) != DEPTH:
        raise ValueError("Unexpected source")

    def watch(i):
        def observe(module, args):
            value = args[0]

            def save(grad):
                with torch.no_grad():
                    delta = (value.float() * grad.float()).sum(1)
                    scores[0, i].add_(delta.view(-1, 2, WIDTH).sum(1).square().sum(0))
                    scores[1, i].add_(
                        (value.float().square() * live[:, :, None]).sum((0, 1))
                    )

            value.register_hook(save)

        return observe

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(watch(i))
        for i, layer in enumerate(model.layers)
    ]
    try:
        cases = pairs(TUNE)
        for start in range(0, len(cases), BATCH):
            inputs = batch(engine, cases[start : start + BATCH])
            live = inputs[0].attention_mask
            evaluate(engine, inputs, True).sum().backward()
            print(
                "Teacher changes measured", min(len(cases), start + BATCH), flush=True
            )
    finally:
        for hook in handles:
            hook.remove()
    if not torch.isfinite(scores).all() or scores.min() < 0 or scores.sum(2).min() <= 0:
        raise ValueError("Invalid channel effects")
    return scores.cpu()


def ranks(scores):
    import torch

    a, c = scores.argsort(dim=2, descending=True, stable=True)
    rng = torch.Generator().manual_seed(SEED)
    return {
        "sensitive": a,
        "quiet": a.flip(1),
        "energy": c,
        "random": torch.stack(
            [torch.randperm(WIDTH, generator=rng) for _ in range(DEPTH)]
        ),
    }


def swap(indices):
    def apply(module, args):
        value = args[0].clone()
        here = value[:, -1]
        other = here.reshape(-1, 2, here.shape[-1]).flip(1).reshape_as(here)
        here[:, indices] = other[:, indices]
        return (value,)

    return apply


def intervene(engine, scores, panel):
    import torch

    groups = ranks(scores)
    inputs = [
        batch(engine, pairs(panel)[i : i + BATCH])
        for i in range(0, len(pairs(panel)), BATCH)
    ]

    def measure():
        return torch.cat([evaluate(engine, z) for z in inputs]).cpu()

    with torch.inference_mode():
        base = measure()
        result = {"base": base.tolist()}
        for site in SITES:
            for k, order in groups.items():
                chosen = order[site, :ACTIVE].cuda()
                module = network(engine).layers[site].mlp.down_proj
                hook = module.register_forward_pre_hook(swap(chosen))
                try:
                    result[f"{site}-{k}"] = measure().tolist()
                finally:
                    hook.remove()
            print("Exchanged gated activations", panel, site, flush=True)
        if not torch.equal(base, measure()):
            raise ValueError("Hook rollback failed")
        return result


def checked(file=None):
    import math

    data = ref.STORE.load(file or DONE, config())
    if (
        set(data) != {"scores", VERIFY, REPEAT}
        or checksum(SCORES) != data["scores"]
        or SCORES.stat().st_size != 8 * DEPTH * WIDTH
    ):
        raise ValueError("Changed channel ranks")
    for panel in (VERIFY, REPEAT):
        if set(data[panel]) != {"base", *(f"{i}-{k}" for i in SITES for k in ORDER)}:
            raise ValueError("Missing trial")
        for results in data[panel].values():
            if (
                len(results) != len(pairs(panel))
                or not results
                or not all(map(math.isfinite, results))
            ):
                raise ValueError("Invalid pair margins")
    return data


def run():
    import torch

    from rule_cross import signature

    torch.set_num_threads(3)
    if DONE.is_file():
        checked()
        return
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Changed model")
    engine = b.infer.Student(direct=True)
    engine.model.requires_grad_(False)
    scores = rank(engine)
    scores.numpy().astype("<f4").tofile(SCORES)
    data = {"scores": checksum(SCORES)}
    for panel in (VERIFY, REPEAT):
        data[panel] = intervene(engine, scores, panel)
    ref.STORE.save(DONE, cfg, data, checked)
    print("Verified both exchanges and exact restoration", flush=True)


def job():
    from campaign import Work

    return Work(
        "reasoning-change-ranks",
        DONE,
        ("./torch-run", SCRIPT.name),
        tuple(reference(s)[1].marker(b.LONG) for s in PANELS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        run()
