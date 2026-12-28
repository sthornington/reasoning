"""Benchmark the native distillation teachers with the deployment answer policy."""

import argparse
import math
from contextlib import contextmanager

import work_repeat as r
import writer_distill as w
from download import MODELS
from followups import row
from infer import Student
from skills_probe import digest
from width_study import read

live = r.live
ROLES = {"dense": "14B", "student": "3B"}
PANELS = {"repeat": "Repeat", "main": "Main"}
BATCH = 24
RESUME_BATCH = 6


def panel(name):
    if name == "repeat":
        return *r.panel(), r.cached()
    if name == "main":
        return live.fresh(), live.layouts(), live.cached()[1]
    raise ValueError("Unknown teacher comparison")


def marker(role, name):
    if role not in ROLES or name not in PANELS:
        raise ValueError("Unregistered reference")
    return w.t.ROOT / f"reference-{role}-{name}.json"


def job(role, name):
    from campaign import Work

    return Work(
        f"writer-reference-{role}-{name}",
        marker(role, name),
        ("./torch-run", "writer_reference.py", role, name),
        (r.INPUTS if name == "repeat" else live.INPUTS,),
    )


def config(role, name):
    marker(role, name)
    qs, games, ids = panel(name)
    requests = live.pr.prompts(qs, games)
    signature = digest((requests, [ids[p] for p in requests]))
    if signature != (r.PINNED if name == "repeat" else live.PINNED):
        raise ValueError("Changed comparison prompts")
    return {
        "version": 1,
        "role": "teacher",
        "native_checkpoint": role,
        "model": list(MODELS[role]),
        "panel": name,
        "mode": "reserve",
        "cases": digest(qs),
        "layouts": digest((live.GAME, games)),
        "inputs": signature,
        "batch": BATCH,
        "finish_batch": RESUME_BATCH,
        "work": live.reserve.CAP,
        "suffix": live.reserve.END,
        "answer": live.reserve.LIMIT,
    }


def check_inputs(tok, name):
    qs, games, inputs = panel(name)
    requests = live.pr.prompts(qs, games)
    ids = live.pr.tokenize(tok, requests)["deliberating"]
    if (
        digest(sorted(tok.get_vocab().items())) != w.VOCAB
        or tok.pad_token_id != 11
        or ids != [inputs[p] for p in requests]
    ):
        raise ValueError("Mismatched vocabulary or prompt")
    return inputs


def truncate(tail, budget):
    if 2 in tail:
        end = tail.index(2) + 1
        if any(x != 11 for x in tail[end:]):
            raise ValueError("Unexpected output after EOS")
        tail = tail[:end]
    elif len(tail) != budget:
        raise ValueError("Incomplete history")
    if not 1 <= len(tail) <= budget:
        raise ValueError("Over budget")
    return {
        "tokens": tail,
        "tokens_predicted": len(tail),
        "truncated": False,
        "stop_type": "eos" if tail[-1] == 2 else "limit",
    }


class Native:
    """Supply native generation to the same decoder and controller as the GGUF."""

    decode = live.pr.Portable.decode

    def __init__(self, engine, mode):
        self.engine = engine
        self.mode = mode
        self.client = self

    def request(self, path, payload):
        if path != "/detokenize":
            raise ValueError("Unexpected decoder request")
        return {
            "content": self.engine.tok.decode(
                payload["tokens"],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        }

    def complete(self, rows, budget):
        import torch

        if not 0 < budget <= live.reserve.CAP or len(rows) > BATCH:
            raise ValueError("Bad request")
        cap = BATCH if budget == live.reserve.CAP else RESUME_BATCH
        result = []
        for i in range(0, len(rows), cap):
            batch = rows[i : i + cap]
            width = max(map(len, batch))
            ids = torch.tensor(
                [[11] * (width - len(x)) + x for x in batch], device="cuda"
            )
            mask = torch.tensor(
                [[0] * (width - len(x)) + [1] * len(x) for x in batch], device="cuda"
            )
            with torch.inference_mode():
                seq = self.engine.model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=budget,
                    do_sample=False,
                    pad_token_id=11,
                    eos_token_id=2,
                )
            if not torch.equal(seq[:, :width], ids):
                raise ValueError("Changed prompt")
            result.extend(truncate(tail, budget) for tail in seq[:, width:].tolist())
        return result


@contextmanager
def runner(plan):
    import torch

    role, name = plan["native_checkpoint"], plan["panel"]
    if plan != config(role, name):
        raise ValueError("Different teacher or budget")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    model = Student(role=role, direct=True)
    ids = check_inputs(model.tok, name)
    regular = Native(model, "deliberating")
    direct = Native(model, "direct")
    yield lambda rows: live.reserve.generate(regular, direct, [ids[p] for p in rows])


def checked(role, name):
    data = read(marker(role, name))
    qs, games, _ = panel(name)
    hits, pairs, groups = live.check_panel(data, config(role, name), qs, games)
    if not 0 < data["buffers"]["peak_mib"] < math.inf:
        raise ValueError("Missing teacher allocation")
    return {
        "answers": sum(hits.values()),
        "pairs": {k for k, v in pairs.items() if v},
        "wins": {g["uid"] for g in data["games"] if g["correct"]},
        "groups": groups,
        "seconds": sum(a for a, _ in data["calls"]),
        "peak": data["buffers"]["peak_mib"],
    }


def run(role, name):
    live.run_plan(marker(role, name), config(role, name), panel_inputs=panel(name))
    checked(role, name)


def report():
    rows, details, losses = [], [], []
    for name, label in PANELS.items():
        if not any(marker(role, name).exists() for role in ROLES):
            continue
        qs, games, _ = panel(name)
        for role, model in ROLES.items():
            if not marker(role, name).exists():
                continue
            stats = checked(role, name)
            rows.append(
                row(
                    label,
                    model,
                    f"{stats['answers']} / {len(qs)}",
                    f"{len(stats['pairs'])} / {len(qs) // 2}",
                    f"{len(stats['wins'])} / {len(games)}",
                    f"{stats['seconds']:,.1f}",
                    f"{stats['peak']:,.0f}",
                )
            )
            for n in w.t.WIDTHS:
                for k in (w.pg.base(n), *w.keys(n)):
                    if name == "repeat":
                        if not r.marker(k).exists():
                            continue
                        s = r.checked(k)
                        pairs, wins = s["pairs"], s["wins"]
                    else:
                        if not r.z.marker(k).exists():
                            continue
                        pairs, wins = r.z.checked(k)[:2]
                    details.append(
                        row(
                            label,
                            model,
                            w.t.FILES[k],
                            len(pairs & stats["pairs"]),
                            len(stats["pairs"] - pairs),
                            len(pairs - stats["pairs"]),
                            len(wins & stats["wins"]),
                            len(stats["wins"] - wins),
                        )
                    )
                    cells = []
                    for skill in r.DOMAINS:
                        right = set(stats["groups"][skill]) & stats["pairs"]
                        cells.append(f"{len(right - pairs)} / {len(right)}")
                    losses.append(row(label, model, w.t.FILES[k], *cells))
    if not rows:
        return []
    lines = [
        "### How many of the training teacher’s own successes survive?",
        "",
        "The 14B and 3B references use native BF16 weights, the same verified prompt tokens, interactive feedback and 768-token answer controller as the standalone students. Peak allocation reports PyTorch GPU memory, which uses different accounting from the GGUF buffer totals. Batched times exclude loading.",
        "",
        "| Panel | Reference | Answers | Pairs | Games | Seconds | Peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if details:
        lines += [
            "Kept and lost count teacher successes. Extra counts student pairs missed by this teacher. Each prompt pair requires two correct answers.",
            "",
            "| Panel | Reference | Student | Kept | Lost | Extra | Games kept | Games lost |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            *details,
            "",
            "Teacher successes lost out of all teacher successes by skill.",
            "",
            row("Panel", "Reference", "Student", *r.DOMAINS),
            row("---", "---", "---", *(["---:"] * len(r.DOMAINS))),
            *losses,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("panel", choices=PANELS)
    args = parser.parse_args()
    run(args.role, args.panel)
