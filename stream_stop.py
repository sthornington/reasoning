"""Replay a frozen prefix under three final-answer schedules with equal budgets."""

import argparse
import json
import math
import time

import answer_reserve as policy
import stream_reason as s
from followups import row
from infer import final_text
from inquiry import write
from skills_probe import digest
from width_study import read

CAP = policy.CAP
SUFFIX = {"replay": [], "close": policy.END[:1], "response": policy.END}
LABELS = {
    "native": "Original",
    "replay": "Replay",
    "close": "Close",
    "response": "Close and label",
}


def marker(role, key):
    return s.marker(role, key).with_name("deadline-" + key + ".json")


def config(role, key):
    s.checked(role, key)
    return {
        "version": 1,
        "source": digest(read(s.marker(role, key))),
        "cap": CAP,
        "suffixes": SUFFIX,
        "budget": s.BUDGET,
        "batch": 7,
    }


def open_prefix(ids):
    if len(ids) < CAP or 35 in ids[:CAP]:
        return None
    return ids[:CAP]


def finish(engine, batch, mode):
    import torch

    tok = engine.tok
    suffix = SUFFIX[mode]
    width = max(map(len, batch))
    xs = [x + suffix for x in batch]
    ids = torch.tensor(
        [
            [tok.pad_token_id] * (width - len(x)) + v
            for x, v in zip(batch, xs, strict=True)
        ],
        device="cuda",
    )
    mask = torch.tensor(
        [[0] * (width - len(x)) + [1] * (len(x) + len(suffix)) for x in batch],
        device="cuda",
    )
    left = s.BUDGET - CAP - len(suffix)
    with torch.inference_mode():
        seq = engine.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=left,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    if not torch.equal(seq[:, : ids.shape[1]], ids):
        raise ValueError("Changed prefix")
    return [decode(tok, tail, mode) for tail in seq[:, ids.shape[1] :].tolist()]


def decode(tok, tail, mode):
    ended = tok.eos_token_id in tail
    if ended:
        tail = tail[: tail.index(tok.eos_token_id)]
    n = CAP + len(SUFFIX[mode]) + len(tail)
    if n > s.BUDGET or (not ended and n != s.BUDGET):
        raise ValueError("Changed token budget")
    # A supplied closing marker or response label never counts as model output.
    text = tok.decode(tail, skip_special_tokens=False) if ended else ""
    answer = final_text(("[THINK]" if mode == "replay" else "") + text) if ended else ""
    return answer, n, ended


def branch(engine, prompts, native, traces):
    if (
        engine.tok.eos_token_id != 2
        or engine.tok.decode(policy.END) != "[/THINK]Response:"
        or engine.tok.decode([35]) != "[/THINK]"
    ):
        raise ValueError("Wrong closing tokens")
    cache = s.r.cached()
    ids = []
    rows = []
    for i, (prompt, item, work) in enumerate(
        zip(prompts, native["rows"], traces, strict=True)
    ):
        if len(work) != item["length"] or 2 in work:
            raise ValueError("Incorrect private token history")
        prefix = open_prefix(work)
        if prefix is not None:
            ids.append(cache[prompt] + prefix)
            rows.append(i)
    data = {"indices": rows, "branches": {}}
    for mode in SUFFIX:
        start = time.monotonic()
        result = []
        for i in range(0, len(ids), 7):
            result.extend(finish(engine, ids[i : i + 7], mode))
        data["branches"][mode] = {
            "replies": result,
            "seconds": time.monotonic() - start,
        }
    return data


def score(native, data):
    cases = s.questions()
    s.scores(native)
    idx = data["indices"]
    if (
        idx != sorted(set(idx))
        or not set(idx) <= set(range(len(cases)))
        or set(data["branches"]) != set(SUFFIX)
        or any(native["rows"][i]["length"] < CAP for i in idx)
    ):
        raise ValueError("Invalid replay set")
    result = {}
    for mode, arm in [("native", None), *data["branches"].items()]:
        hits = {r["uid"]: r["correct"] for r in native["rows"]}
        if arm is not None:
            if not 0 <= arm["seconds"] < math.inf:
                raise ValueError("Bad replay duration")
            for i, (pred, n, done) in zip(idx, arm["replies"], strict=True):
                if (
                    not isinstance(pred, str)
                    or type(done) is not bool
                    or type(n) is not int
                    or not CAP + len(SUFFIX[mode]) <= n <= s.BUDGET
                    or (not done and (pred or n != s.BUDGET))
                ):
                    raise ValueError("Inconsistent final reply")
                q = cases[i]
                hits[q.uid] = bool(
                    done and pred.strip().casefold() == q.answer.casefold()
                )
        pairs, _ = s.r.live.paired_questions(cases, hits)
        result[mode] = (
            sum(hits.values()),
            {k for k, v in pairs.items() if v},
            sum(hits[cases[i].uid] and not native["rows"][i]["done"] for i in idx),
        )
    return result


def record_digest(data):
    """The original receipt hashes each reply as a tuple. JSON loads it as a list."""
    canonical = {
        **data,
        "branches": {
            name: {**arm, "replies": [tuple(item) for item in arm["replies"]]}
            for name, arm in data["branches"].items()
        },
    }
    return digest(canonical)


def verify(role, key, doc):
    if doc["config"] != config(role, key) or doc["digest"] != record_digest(
        doc["data"]
    ):
        raise ValueError("Changed schedule or records")
    return score(read(s.marker(role, key))["data"], doc["data"])


def checked(role, key):
    return verify(role, key, read(marker(role, key)))


def save(role, key, native, record):
    prior = read(s.marker(role, key))["data"]
    if prior["rows"] != native["rows"]:
        raise ValueError("Replayed native answers changed")
    score(prior, record)
    doc = {"config": config(role, key), "data": record, "digest": record_digest(record)}
    verify(role, key, json.loads(json.dumps(doc)))
    write(marker(role, key), doc)
    print(
        "Final answers",
        role,
        key,
        {k: v[0] for k, v in checked(role, key).items()},
        flush=True,
    )


def jobs(role):
    from campaign import Work

    for key in s.sp.LABELS:
        yield Work(
            f"stream-stop-{role}-{key}",
            marker(role, key),
            ("./torch-run", "stream_stop.py", role, key),
            (s.marker(role, key),),
        )


def report():
    table = []
    losses = []
    transfers = []
    if not s.r.marker("teacher").exists():
        return []
    strong = s.teacher()
    domains = [
        {q.uid.rsplit("-", 1)[0] for q in s.questions() if q.domain == k}
        for k in s.r.DOMAINS
    ]
    for role, name in s.tr.LABELS.items():
        intact = checked(role, "intact") if marker(role, "intact").exists() else None
        for key, label in s.sp.LABELS.items():
            if not marker(role, key).exists():
                continue
            stats = checked(role, key)
            if intact and key != "intact":
                full = intact["response"][1] & strong
                narrow = stats["response"][1] & strong
                new_full = full - intact["native"][1]
                new_narrow = narrow - stats["native"][1]
                transfers.append(
                    row(
                        name,
                        label,
                        len(full),
                        len(narrow),
                        len(full & narrow),
                        len(full - narrow),
                        len(narrow - full),
                        len(new_full & new_narrow),
                    )
                )
            old = stats["native"][1]
            n = len(read(marker(role, key))["data"]["indices"])
            for mode, title in LABELS.items():
                count, hits, recovered = stats[mode]
                if mode in ("native", "response"):
                    losses.append(
                        row(
                            name,
                            label,
                            title,
                            *(
                                f"{len((strong - hits) & group)} / {len(strong & group)}"
                                for group in domains
                            ),
                        )
                    )
                table.append(
                    row(
                        name,
                        label,
                        title,
                        n,
                        count,
                        recovered,
                        len(hits),
                        len(hits & strong),
                        len(hits - old),
                        len(old - hits),
                    )
                )
    title = "### How many timeouts can the same model recover?"
    intro = "In this [stopping trial](ACTIVATIONS.md#how-many-timeouts-can-the-same-model-recover) replay starts from the first 741 generated tokens whenever the work field is still open. The 768-token cap includes any supplied closing tokens. Unaffected answers stay fixed. Recovered counts correct answers to questions where the original timed out. Pair gains and losses are relative to original decoding. These are alternative schedules for the same questions."
    if not table:
        return [title, "", intro, "", "No replay has completed.", ""]
    return [
        title,
        "",
        intro,
        "",
        "| Model | Fit | Ending | Branched | Correct /28 | Recovered | Pairs /14 | Teacher kept /13 | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "For each skill, the first count is the number of teacher successes missed by the student. The denominator is the number of pairs the teacher solved out of two. Each row uses one fixed schedule for all skills.",
        "",
        "| Model | Fit | Ending | Balance | Order | Grid | Evidence | Logic | Riddle | Rule |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *losses,
        "",
        *(
            [
                "Both files now use the same closing marker and response label at the deadline. Count only pairs the teacher solved. Shared gains require that both files failed with original decoding and both succeeded with the intervention.",
                "",
                "| Model | Fit | Intact | Edited | Both | Intact only | Edited only | Shared gains |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *transfers,
                "",
            ]
            if transfers
            else []
        ),
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=s.tr.SIZES)
    cli.add_argument("key", choices=s.sp.LABELS)
    args = cli.parse_args()
    s.run(args.role, args.key)
