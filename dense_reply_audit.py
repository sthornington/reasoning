"""Classify final reply formats on replay without retaining work or prose."""

import re
import sys
from pathlib import Path
from time import monotonic

import dense_thought_free as v
from binding_portable import checksum
from width_study import read

ROOT = v.ROOT / "format"
ORDER = (v.SMALL, v.WIDE)
CLEAN = ("strict", "response", "answer", "plain", "decorated")
INVALID = ("timeout", "no-close", "empty", "both", "prose", "other")


def marker(k):
    if k not in ORDER:
        raise ValueError("Unregistered replay")
    return ROOT / (k + ".json")


def category(text, done, closed):
    if not done:
        return "timeout", ""
    if not closed:
        return "no-close", ""
    text = text.strip()
    if not text:
        return "empty", ""
    if text in ("YES", "NO"):
        return "strict", text
    for pattern, key in (
        (r"response\s*:\s*(yes|no)[.!]?", "response"),
        (r"answer\s*:\s*(yes|no)[.!]?", "answer"),
        (r"(yes|no)[.!]?", "plain"),
        (r"\*\*(yes|no)\*\*[.!]?", "decorated"),
        (r"\\boxed\{(yes|no)\}[.!]?", "decorated"),
    ):
        match = re.fullmatch(pattern, text, re.IGNORECASE | re.ASCII)
        if match:
            return key, match[1].upper()
    choices = set(re.findall(r"\b(?:YES|NO)\b", text.upper()))
    return ("both" if len(choices) > 1 else "prose" if choices else "other"), ""


def config(k):
    marker(k)
    return {
        "source": checksum(Path(__file__)),
        "original": read(v.marker(k))["digest"],
        "generation": v.config(k),
    }


def verify(rows, reference):
    if len(rows) != len(reference):
        raise ValueError("Truncated replay")
    for (kind, answer, n, done), src in zip(rows, reference, strict=True):
        if (
            kind not in CLEAN + INVALID
            or type(n) is not int
            or type(done) is not bool
            or (answer not in ("YES", "NO") if kind in CLEAN else answer != "")
            or (kind == "timeout") != (not done)
            or [answer if kind == "strict" else "", n, done] != src
        ):
            raise ValueError("Unpaired replay")


def checked(k, file=None):
    doc = v.m.load(file or marker(k), config(k))
    verify(doc["rows"], v.checked(k)["rows"])
    if not 0 < doc["seconds"] < 1e6:
        raise ValueError("No replay cost")
    return doc


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    ref = v.checked(k)
    plan = cfg["generation"]
    ids = v.ids()
    ps = v.prompts()
    path = v.net.model(k)
    if checksum(path) != plan["model"]:
        raise ValueError("Different checkpoint")
    rows = []
    start = monotonic()
    with (
        dest.with_suffix(".log").open("w") as log,
        v.live.server(
            path,
            str(v.runtime.SERVER),
            slots=v.live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=v.live.pr.CONTEXT,
            adapter=None,
        ) as client,
    ):
        v.live.pr.check_template(client)
        engine = v.live.pr.Portable(client, v.live.BATCH, "deliberating")
        for i in range(0, len(ps), v.live.BATCH):
            batch = ps[i : i + v.live.BATCH]
            raw = engine.complete([ids[q] for q in batch], v.h.BUDGET)
            if len(raw) != len(batch):
                raise ValueError("Truncated batch")
            for result in raw:
                text, n, done = engine.decode(result, v.h.BUDGET)
                rows.append(
                    [*category(text, done, 35 in result["tokens"]), n + int(done), done]
                )
            print("Format replay", k, len(rows), flush=True)
    if checksum(path) != plan["model"]:
        raise ValueError("Model changed")
    verify(rows, ref["rows"])
    v.m.save(
        dest,
        cfg,
        {"rows": rows, "seconds": monotonic() - start},
        lambda f: checked(k, f),
    )
    print(
        "Verified native categories",
        k,
        {a: sum(r[0] == a for r in rows) for a in CLEAN + INVALID},
        flush=True,
    )


def job(k):
    from campaign import Work

    return Work(
        "thought-replay-" + k,
        marker(k),
        (*v.net.n.job().command[:-1], "dense_reply_audit.py", k),
        (v.marker(k),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
