"""Native first attempts with the same instructions and output cap as the teacher."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_cross_direct as direct
import dense_thought_fit as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, m = fit.h, fit.m
live, net = direct.live, direct.trial.net
runtime = direct.common.search.c.m.runtime
WIDE, SMALL, RESET = net.WIDE, net.SMALL, "restore"
EDITS = (fit.POST, fit.PROTECT, fit.PRE, fit.ANS, fit.MIX)
ORDER = (SMALL, WIDE, *EDITS, RESET)
ROOT = fit.ROOT / "generated"
TOKENS = ROOT / "inputs.json"
COUNT = len(h.c.NEW) * fit.p.N


def marker(k):
    if k not in ORDER:
        raise ValueError("Unexpected student")
    return ROOT / (k + ".json")


def prompts():
    panels = h.c.cases()
    return [(h.t.c.SYSTEM, q.prompt) for k in h.c.NEW for q in panels[k]]


def inputs():
    return {
        "driver": checksum(Path(__file__)),
        "tokenizer": live.pr.PINNED,
        "seal": digest(h.c.checked()),
        "prompts": digest(prompts()),
    }


def open_work(row):
    # The direct template has the exact system message and no extra work advice.
    if row[:2] != [1, 17] or row[-4:] != [34, 35, *h.PREFIX]:
        raise ValueError("Changed end of prompt")
    return row[:-3]


def ids(file=TOKENS):
    values = m.load(file, inputs())
    ps = prompts()
    if len(set(ps)) != COUNT or any(
        not row or row[-1] != 34 or 35 in row or len(row) + h.BUDGET >= live.pr.CONTEXT
        for row in values
    ):
        raise ValueError("Invalid independent inputs")
    return dict(zip(ps, values, strict=True))


def tokenize():
    if TOKENS.is_file():
        return ids()
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    rows = live.pr.tokenize(tok, prompts())["direct"]
    values = [open_work(row) for row in rows]
    m.save(TOKENS, inputs(), values, ids)
    print("Matched instructions", len(rows), flush=True)


def config(k):
    marker(k)
    if h.BUDGET != live.BUDGET or h.BUDGET != live.pr.MODES["deliberating"]:
        raise ValueError("Unequal allowances")
    cfg = dict(
        inputs(),
        role="matched-" + k,
        mode="ordinary",
        budget=h.BUDGET,
        batch=live.BATCH,
        runtime=runtime.checked(),
        inputs=read(TOKENS)["digest"],
        model=net.config(WIDE if k == WIDE else SMALL)["model"],
        engine=checksum(Path(live.__file__)),
        decoder=checksum(Path(live.pr.__file__)),
    )
    if k in EDITS:
        cfg["adapter"] = fit.checked()["files"][k]["solo"]["sha256"]
    return cfg


def record(reply):
    if reply.state != "native":
        raise ValueError("No answer controller allowed")
    answer = reply.text.strip() if reply.done else ""
    return [answer if answer in ("YES", "NO") else "", reply.tokens, reply.done]


def validate(rows, partial=False):
    if len(rows) > COUNT or (
        len(rows) < COUNT and (not partial or len(rows) % live.BATCH)
    ):
        raise ValueError("Incomplete native attempt")
    for answer, n, done in rows:
        if (
            type(done) is not bool
            or type(n) is not int
            or not 1 <= n <= h.BUDGET
            or answer not in ("YES", "NO", "")
            or (not done and (answer or n != h.BUDGET))
        ):
            raise ValueError("Invalid native reply")


def buffers(k):
    return direct.budgets(
        marker(k).with_suffix(".log").read_text(errors="replace"), k, adapter=k in EDITS
    )


def checked(k, file=None):
    doc = m.load(file or marker(k), config(k))
    validate(doc["rows"])
    if doc["buffers"] != buffers(k) or not 0 < doc["seconds"] < math.inf:
        raise ValueError("Unverified resources")
    if k == RESET and doc["rows"] != checked(SMALL)["rows"]:
        raise ValueError("Original replies did not replay")
    return doc


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    ps = prompts()
    encoded = ids()
    cfg = config(k)
    tmp = dest.with_suffix(".partial")
    doc = m.load(tmp, cfg) if tmp.exists() else {"rows": [], "seconds": 0}
    rows = doc["rows"]
    validate(rows, True)
    if len(rows) < COUNT:
        with live.runner(
            cfg,
            prompt_ids=encoded,
            run_log=dest.with_suffix(".log"),
            adapter=fit.path(k) if k in EDITS else None,
            executable=runtime.SERVER,
            model_path=net.model(WIDE if k == WIDE else SMALL),
        ) as generate:
            for i in range(len(rows), len(ps), live.BATCH):
                batch = ps[i : i + live.BATCH]
                start = monotonic()
                replies = generate(batch)
                doc["seconds"] += monotonic() - start
                if len(batch) != len(replies):
                    raise ValueError("Missing native reply")
                rows.extend(map(record, replies))
                m.save(tmp, cfg, doc, lambda p: validate(m.load(p, cfg)["rows"], True))
                print("Matched attempts", k, len(rows), flush=True)
    doc["buffers"] = buffers(k)
    m.save(dest, cfg, doc, lambda p: checked(k, p))
    tmp.unlink(missing_ok=True)


def jobs():
    from campaign import Work

    yield Work(
        "thought-encode",
        TOKENS,
        ("./torch-run", "dense_thought_free.py", "encode"),
        (h.c.SEAL,),
    )
    prev = TOKENS
    for k in ORDER:
        yield Work(
            "thought-free-" + k,
            marker(k),
            (*net.n.job().command[:-1], "dense_thought_free.py", k),
            (prev,) + ((fit.DONE,) if k in EDITS else ()),
        )
        prev = marker(k)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        tokenize() if sys.argv[1] == "encode" else run(sys.argv[1])
