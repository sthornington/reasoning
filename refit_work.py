"""Cross the question with its partner's work at constant channel count."""

import argparse
from functools import lru_cache

import refit_transfer as r
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

tr = r.tr
s = tr.p.s.lessons
MODES = ("empty", "verified", "swapped")
LABELS = {"intact": "Original", "cut": "Activation ranking", "random": "Random ranking"}
SIGNATURE = "ed5943da55d80e4af4e64b2bea8a75b79fea5e00f2e6737f6da4268ccfe04168"
BUDGET = 8


@lru_cache(maxsize=1)
def panel():
    pairs = [
        p
        for level in (4, 6)
        for i, p in enumerate(s.cases(851908 + level, level))
        if i % 32 < 8
    ]
    seen = {q.prompt for group in r.panels() for q in group}
    seen.update(q for group in tr.p.panels() for pair in group for q, _, _ in pair)
    if (
        len(pairs) != 64
        or digest(pairs) != SIGNATURE
        or len({x[0] for p in pairs for x in p} - seen) != 128
        or any(a[1] == b[1] or a[2] == b[2] for a, b in pairs)
    ):
        raise ValueError("Panel overlap or invalid counterfactual")
    return [x for p in pairs for x in p]


def marker(role):
    return tr.marker(role).with_name("crossed-work.json")


def spec(role):
    return {
        "version": 1,
        "model": tr.config(role),
        "panel": digest(panel()),
        "source": digest(read(tr.marker(role))),
        "instruction": s.DIRECT,
        "limit": BUDGET,
        "modes": list(MODES),
    }


def assemble(prefixes, work, mode):
    if mode not in MODES or len(prefixes) != len(work) or len(work) % 2 or not work:
        raise ValueError("Unmatched work")
    out = []
    for i, prompt in enumerate(prefixes):
        if (
            prompt[-4:] != [34, *tr.p.s.END]
            or not work[i]
            or set(work[i]) & {2, 34, 35}
        ):
            raise ValueError("Unexpected prompt")
        extra = [] if mode == "empty" else work[i ^ int(mode == "swapped")]
        out.append(prompt[:-3] + extra + tr.p.s.END)
    return out


def replies(engine, inputs):
    import torch

    tok = engine.tok
    result = []
    for start in range(0, len(inputs), 64):
        batch = inputs[start : start + 64]
        width = max(map(len, batch))
        ids = torch.tensor(
            [[tok.pad_token_id] * (width - len(x)) + x for x in batch], device="cuda"
        )
        mask = ids.new_tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch])
        output = engine.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=BUDGET,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        if not torch.equal(output[:, :width], ids):
            raise ValueError("Generation prefix changed")
        for tail in output[:, width:].tolist():
            done = tok.eos_token_id in tail
            if done:
                tail = tail[: tail.index(tok.eos_token_id)]
            elif len(tail) != BUDGET:
                raise ValueError("Premature termination")
            result.append(
                tok.decode(tail, skip_special_tokens=False).strip() if done else None
            )
    return result


def score(rows):
    if len(rows) != 128 or any(a is not None and not isinstance(a, str) for a in rows):
        raise ValueError("Bad replies")

    def matching(offset):
        hits = {
            i
            for i, a in enumerate(rows)
            if a is not None and a.casefold() == panel()[i ^ offset][2].casefold()
        }
        return {i // 2 for i in range(0, len(rows), 2) if {i, i + 1} <= hits}

    return matching(0), matching(1), rows.count(None)


def verify(role, doc):
    data = doc["data"]
    if (
        doc["config"] != spec(role)
        or doc["digest"] != digest(data)
        or set(data) != set(LABELS)
    ):
        raise ValueError("Changed work test")
    for tests in data.values():
        if set(tests) != set(MODES):
            raise ValueError("Missing work condition")
        for rows in tests.values():
            score(rows)
    return data


def run(role):
    import torch

    torch.set_num_threads(2)
    cfg = spec(role)
    engine = tr.Student(role=role, direct=True)
    engine.model.requires_grad_(False)
    prior = tr.checked(role)
    prompts = s.live.pr.tokenize(engine.tok, [(s.DIRECT, q) for q, _, _ in panel()])[
        "direct"
    ]
    work = [engine.tok.encode(w, add_special_tokens=False) for _, w, _ in panel()]
    inputs = {k: assemble(prompts, work, k) for k in MODES}

    def test():
        return {k: replies(engine, ids) for k, ids in inputs.items()}

    with torch.no_grad():
        batches = tr.batches(engine)
        _, indices = tr.calibrate(engine, batches["fit"], cfg["model"])
        control = tr.probe(engine, batches)
        data = {"intact": test()}
        for arm in ("cut", "random"):
            with tr.sliced(tr.core.layers_of(engine), indices[arm], cfg["model"]):
                if tr.count(engine) != prior["narrowed"]:
                    raise ValueError("Changed width")
                probe = tr.probe(engine, batches)
                if arm == "cut":
                    cut = probe
                if tr.p.compare(probe, control, cut) != prior["scores"][arm]:
                    raise ValueError("Channel plan failed replay")
                data[arm] = test()
            tr.same(control, tr.probe(engine, batches))
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(role, doc)
    write(marker(role), doc)


def jobs():
    from campaign import Work

    for role in tr.LABELS:
        yield Work(
            "refit-work-" + role,
            marker(role),
            ("./torch-run", "refit_work.py", role),
            (tr.marker(role),),
        )


def report():
    rows = []
    for role, model in tr.LABELS.items():
        if not marker(role).exists():
            continue
        data = verify(role, read(marker(role)))
        for arm, title in LABELS.items():
            empty, verified, swapped = [score(data[arm][k]) for k in MODES]
            correct = verified[0]
            rows.append(
                row(
                    model,
                    title,
                    len(empty[0]),
                    len(correct),
                    len(swapped[0]),
                    len(swapped[1]),
                    len(correct & swapped[0]),
                    len(correct & swapped[1]),
                    len(correct & empty[0] & swapped[0]),
                    *(v[2] for v in (empty, verified, swapped)),
                )
            )
    if not rows:
        return []
    return [
        "### Does the ranked cut follow the question or the supplied calculation?",
        "",
        "The [crossed calculation test](ACTIVATIONS.md#does-the-ranked-cut-follow-the-question-or-the-supplied-calculation) requires both complete answers on each of 64 pairs. Swapped gives the partner’s calculation. Question and partner count which answer the model produced on both sides under the swap. Kept and flipped restrict those counts to pairs correct with verified work. All three requires the question’s answer under every condition. The final three columns count individual timeouts out of 128.",
        "",
        "| Model | Selection | Empty | Verified | Swapped question | Swapped partner | Kept | Flipped | All three | Empty timeouts | Verified timeouts | Swapped timeouts |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=tr.LABELS)
    run(cli.parse_args().role)
