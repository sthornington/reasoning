"""Measure premature termination specifically at the boundary of a tool argument."""

import restore_web as w
from skills_probe import digest

t = w.t
FILES = (
    "track-24-keepwriting",
    "track-24-quietwriting",
    "track-24-stopwriting",
    "track-24-onesite",
)
DONE = t.ROOT / "continue-command.json"
SUFFIXES = (
    "6e9252473c8937d167a4c5ae1d28a39393435a7b52f96376253a6be1bb99760f",
    "d92e8538762ecdfa2080e5d1527c0bcbb6aa0b14215a51407e52da13e77868f4",
)
EOS = 2
SPACE = 1032
VERB = (1488, 34112)


def config():
    return {
        **w.config(),
        "continue_command": 1,
        "verb": list(VERB),
        "eos": EOS,
        "space": SPACE,
        "suffixes": list(SUFFIXES),
    }


def prefixes(items, completions):
    out = []
    for base, command in zip(items, completions, strict=True):
        if len(command) != 10 or tuple(command[:3]) != (*VERB, SPACE) or EOS in command:
            raise ValueError("Unexpected web command tokens")
        out.extend((base + command[:2], base + command))
    return out


def batches(tok, device):
    import torch

    import card_order_fit as f
    import gate_trial as g

    sources = w.batches(tok, device)
    months = (
        [q["month"] for q, *_ in f.lessons()],
        [g.book.MONTHS[n] for n in sorted(g.book.TOPICS) for _ in range(2)],
    )
    if (
        tok.eos_token_id != EOS
        or tok.decode(list(VERB)) != " WEB"
        or tok.decode([SPACE]) != " "
    ):
        raise ValueError("Changed vocabulary")
    panels = []
    for (ids, (_, end)), requests, labels, pin in zip(
        sources, w.questions(), months, SUFFIXES, strict=True
    ):
        commands = [tok.encode(" WEB " + v, add_special_tokens=False) for v in labels]
        if digest(commands) != pin or any(
            m not in user for m, (_, user) in zip(labels, requests[::2], strict=True)
        ):
            raise ValueError("Unmatched month")
        items = [
            v[: i + 1]
            for v, i in zip(ids[::2].tolist(), end[::2].tolist(), strict=True)
        ]
        seq = prefixes(items, commands)
        inputs = torch.nn.utils.rnn.pad_sequence(
            [ids.new_tensor(a) for a in seq],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        panels.append(
            (
                inputs,
                (
                    torch.arange(len(seq), device=device),
                    ids.new_tensor([len(v) - 1 for v in seq]),
                ),
            )
        )
    return panels


def measure(logits, *, end=EOS, space=SPACE):
    import torch

    values = logits.float().clone()
    actual = values.argmax(1)
    closing = values[:, end].clone()
    values[:, end] = -torch.inf
    return {
        "margin": (values.amax(1) - closing).tolist(),
        "start": (actual != end).tolist(),
        "space": (actual == space).tolist(),
    }


def plan(panel):
    selected, control = w.select(panel)
    leader = max(
        selected,
        key=lambda i: w.compare(panel["base"], panel["layers"][str(i)]["all"])[2],
    )
    return dict(
        zip(
            FILES,
            (
                (w.FIT, w.RAW, selected),
                (w.FIT, w.RAW, control),
                (w.RAW, w.FIT, selected),
                (w.FIT, w.RAW, [leader]),
            ),
            strict=True,
        )
    )


def check_readout(record):
    w.validate_measure(record)
    if any(
        type(space) is not bool or (space and not continuing)
        for space, continuing in zip(record["space"], record["start"], strict=True)
    ):
        raise ValueError("Inconsistent continuation and separator")


def validate(cfg, data):
    w.validate(cfg, data, interventions=plan, check_readout=check_readout)


def verified():
    return w.verified(marker=DONE, spec=config, check=validate)


def checked(k):
    if k not in FILES:
        raise ValueError("Unknown command continuation edit")
    cfg, data = verified()
    return {**cfg, **data["files"][k]}


def job():
    import command_starts as cs
    from campaign import Work

    return Work(
        "continue-command-scan",
        DONE,
        ("./torch-run", "continue_command.py"),
        (w.DONE, cs.marker(w.FIT), cs.marker(w.RAW)),
    )


if __name__ == "__main__":
    w.run(
        marker=DONE,
        spec=config,
        check=validate,
        prepare=batches,
        readout=measure,
        interventions=plan,
    )
