"""Distinguish requesting an updated observation from using it once returned."""

import card_order_fit as cards
import record_transfer as t
from skills_probe import digest
from width_study import read

e, m = t.e, t.m
DONE = m.ROOT / "record-return.json"
N = 24
LEAD = 2.0


def examples():
    source = cards.lessons()
    cat = read(cards.e.SNAPSHOT)
    crossed = e.examples()
    if digest(crossed) != e.PROMPTS:
        raise ValueError("Different crossing")
    groups = []
    for split, old in enumerate(crossed):
        cases = source[split * 12 : (split + 1) * 12]
        result = []
        for n in range(e.QUADS):
            for side in (0, 1):
                before = old[4 * n + 1 + side]
                matched = old[4 * n + 3 * side]
                q, _, _, actions = cases[(n + 2 * side) % 12]
                if (
                    before["gold"] != actions[1]
                    or matched["gold"] != actions[2]
                    or not before["user"].startswith(q["q"] + "\n")
                ):
                    raise ValueError("Wrong teacher action")
                body = before["user"].rsplit("\n", 1)[0]
                prompt = {**q, "q": body, "need": "both"}
                if cards.e.prompt(prompt, [], cat) != (
                    before["system"],
                    before["user"],
                ):
                    raise ValueError("Different starting evidence")
                month = q["month"]
                record = cards.e.source_text(cat, "web", month)
                system, user = cards.e.prompt(prompt, [("web", month)], cat)
                if (
                    record in body
                    or record not in matched["user"]
                    or not user.startswith(
                        body + "\nAction " + actions[1] + "\n" + record + "\n"
                    )
                ):
                    raise ValueError("Wrong returned record")
                result.append({"system": system, "user": user, "gold": actions[2]})
        groups.append(result)
    if len({q["user"] for group in groups + crossed for q in group}) != 2 * (
        N + e.COUNT
    ):
        raise ValueError("Repeated returned evidence")
    return groups


PROMPTS = "6dc6b65f81830c9489039d7e028a998b228a6d114d0d78e148a1ad03165b3bf6"
STOP, FLAT, STAY = m.RETURN
FILES = (t.PARENT, t.MATCH, *m.RETURN)


def config():
    if digest(examples()) != PROMPTS:
        raise ValueError("Wrong prompts")
    return {
        **t.config(),
        "earlier": digest(t.checked()),
        "returned": PROMPTS,
        "lead": LEAD,
    }


def batches(tok):
    import transfer

    return [
        e.batch([transfer.encode(tok, q) for q in group], tok.pad_token_id, "cuda")
        for group in examples()
    ]


def objectives(wanted, logits, groups):
    import torch

    if (
        len(groups) != 4
        or any(not group for group in groups)
        or logits.shape != (N, sum(map(len, groups)))
        or wanted.shape != (e.COUNT, logits.shape[1])
    ):
        raise ValueError("Incomplete decision set")
    n = len(groups[0]) + len(groups[1])
    gap = logits[:, :n].amax(1) - logits[:, n:].amax(1)
    decrease = (-LEAD - gap).clamp(min=-t.CAP, max=0)
    result = {}
    for k, value in ((STOP, decrease), (FLAT, decrease.mean()), (STAY, 0.0)):
        extra = torch.zeros_like(logits)
        extra[:, :n] = torch.as_tensor(value).reshape(-1, 1)
        result[k] = torch.cat([wanted, extra])
    return result


def validate(cfg, data):
    t.validate(cfg, data, files_expected=m.RETURN)
    if data["panels"][t.PARENT] != t.checked()["panels"][t.PARENT]:
        raise ValueError("Changed source measurements")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed return experiment")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "record-return-239", DONE, ("./torch-run", "record_return.py"), (t.DONE,)
    )


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown file")
    return t.d.live.s.marker(k).with_name("returned.json")


def trial_spec(k):
    return {
        **t.d.live.config(k),
        "returned": PROMPTS,
    }


def score(records, groups):
    if len(records) != 2 * N or len(groups) != 2:
        raise ValueError("Missing return")
    result = []
    for i, group in enumerate(groups):
        web = facts = verdict = right = 0
        if len(group) != N:
            raise ValueError("Missing exhibit")
        for q, (text, n, done) in zip(group, records[N * i : N * (i + 1)], strict=True):
            if (
                not isinstance(text, str)
                or type(done) is not bool
                or type(n) is not int
                or not 0 < n <= 24
                or (not done and (text or n != 24))
            ):
                raise ValueError("Bad reply")
            label = text.split(maxsplit=1)[0] if done and text.strip() else ""
            web += label == "WEB"
            facts += label == "FACT"
            verdict += label in ("YES", "NO")
            right += done and text.strip() == q["gold"]
        result.append([web, facts, verdict, N - web - facts - verdict, right])
    return result


def verified_rows(k):
    doc = read(marker(k))
    groups = examples()
    if (
        doc["config"] != trial_spec(k)
        or digest(groups) != PROMPTS
        or doc["digest"] != digest(doc["rows"])
    ):
        raise ValueError("Wrong return test")
    return doc["rows"], score(doc["rows"], groups)


def results(k):
    return verified_rows(k)[1]


def trial(k):
    from inquiry import write

    cfg = trial_spec(k)
    groups = examples()
    if digest(groups) != PROMPTS or m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Student or prompts changed")
    prompts = [(v["system"], v["user"]) for group in groups for v in group]
    answers = [list(v) for v in t.d.live.s.generate(k, marker(k), prompts, cfg)]
    score(answers, groups)
    if cfg != trial_spec(k) or m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Student changed")
    write(marker(k), {"config": cfg, "rows": answers, "digest": digest(answers)})
    print(k, results(k))


def trials():
    from campaign import Work

    for k in FILES:
        yield Work(
            k + "-returned",
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "record_return.py",
                k,
            ),
            (DONE, t.d.live.s.c.marker(k, "direct")),
        )


def report():
    from followups import row

    if not DONE.exists():
        return []
    doc = checked()
    rows = []
    for k in m.RETURN:
        f = doc["files"][k]
        scores = doc["panels"][k]
        rows.append(
            row(
                m.ALL[k],
                f"{f['parameters']:,}",
                f"{f['bytes']:,}",
                *(f"{x:.3f}" for x in doc["errors"][k]),
                *(f"{sum(p['contrast']) / e.QUADS:+.3f}" for p in scores),
            )
        )
    lines = [
        "### Can an edit preserve the decision to stop after a lookup?",
        "",
        "Each file uses the [same 14B contrast targets](ACTIVATIONS.md#can-the-weight-edit-learn-when-to-stop-searching) on the original 96 fit prompts and 24 additional positions after retrieving a current measurement. Error is the sum of squared deviations from each file’s own target on all 120 positions, before fitting, with a fixed normalization divisor and after reloading the actual file. The final two columns measure the mean WEB contrast before retrieval on the original sets of four. Both controls have the same edit budget.",
        "",
        "| File | Parameters | Bytes | Starting error | Predicted | Reloaded | Fit contrast | Check contrast |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    post, replies = [], {}
    for k in FILES:
        if marker(k).exists():
            records, values = verified_rows(k)
            replies[k] = [text.strip() for text, _, _ in records[N:]]
            for label, counts in zip(("Fit", "Check"), values, strict=True):
                post.append(row(m.ALL[k], label, *counts))
    if post:
        lines.extend(
            [
                "Each prompt includes the original stale record and the current observation returned by the correct web call. The first four counts classify the opening word of 24 free replies. Correct requires an exact verdict, exhibit number and measurement. We supply the call here. The independent catalog requires the model to make that call itself.",
                "",
                "| Model | Group | WEB | FACT | Verdict | Other | Correct /24 |",
                "|---|---|---:|---:|---:|---:|---:|",
                *post,
                "",
            ]
        )
    if STOP in replies and FLAT in replies:
        equal = sum(a == b for a, b in zip(replies[STOP], replies[FLAT], strict=True))
        source = sum(text.split()[:1] == ["USGS"] for text in replies[STOP])
        lines.extend(
            [
                f"On the check panel the conditional and mean edits gave identical replies after trimming whitespace on {equal} of {N} questions. The conditional edit began {source} replies with the source name, which is outside the allowed actions.",
                "",
            ]
        )
    return lines


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("key", nargs="?", choices=FILES)
    key = parser.parse_args().key
    if key is None:
        t.run(extra=sys.modules[__name__])
    else:
        trial(key)
