"""Cross model-supplied instructions with answer timing. Never persist work."""

import sys
from pathlib import Path
from time import monotonic

import dense_reply_audit as audit
import reserved_replay
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v = audit.v
live = v.live
reserve = live.reserve
ROOT = v.ROOT / "boundary"
TOKENS = ROOT / "encoded.json"
PLAIN, NATIVE = SETTINGS = ("same", "template")
FREE, RESERVED, EMPTY = MODES = ("ordinary", "reserved", "immediate")


def marker(k, setting):
    audit.marker(k)
    if setting not in SETTINGS:
        raise ValueError("Unknown template")
    return ROOT / (k + "-" + setting + ".json")


def setup():
    return {
        "source": checksum(Path(__file__)),
        "inputs": read(v.TOKENS)["digest"],
        "prompts": digest(v.prompts()),
        "template": live.pr.PINNED,
    }


def matched(raw, new):
    # The native system message contains one complete example of a work section.
    # The question and the actual generation prompt begin at the system terminator.
    if raw.count(18) != 1 or new.count(18) != 1:
        return False
    prefix = new[: new.index(18)]
    return (
        new[:2] == raw[:2] == [1, 17]
        and prefix.count(34) == prefix.count(35) == 1
        and prefix.index(34) < prefix.index(35)
        and new[new.index(18) :] == raw[raw.index(18) :]
        and raw[-1:] == [34]
        and 35 not in raw
        and len(raw) < len(new) < live.pr.CONTEXT - v.h.BUDGET
    )


def ids(file=TOKENS):
    values = v.m.load(file, setup())
    old = list(v.ids().values())
    if len(values) != v.COUNT or any(
        not matched(raw, new) for raw, new in zip(old, values, strict=True)
    ):
        raise ValueError("Unexpected template variant")
    return {PLAIN: old, NATIVE: values}


def tokenize():
    if TOKENS.exists():
        return ids()
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    live.pr.verified_inputs(tok)
    doc = live.pr.tokenize(tok, v.prompts())
    if [v.open_work(x) for x in doc["direct"]] != list(v.ids().values()):
        raise ValueError("Different native inputs")
    v.m.save(TOKENS, setup(), doc["deliberating"], ids)
    print("Verified paired templates", v.COUNT, flush=True)


def config(k, setting):
    marker(k, setting)
    return {
        "base": v.config(k),
        "setting": setting,
        "study": setup(),
        "encoding": read(TOKENS)["digest"],
        "policy": [reserve.CAP, reserve.END, reserve.LIMIT],
        "control": checksum(Path(reserve.__file__)),
        "splitter": checksum(Path(reserved_replay.__file__)),
        "reference": read(audit.marker(k))["digest"],
    }


def direct_reply(engine, prompts):
    raw = engine.complete(prompts, reserve.LIMIT)
    if len(raw) != len(prompts):
        raise ValueError("Missing answer")
    rows = []
    for result in raw:
        text, _, done = engine.decode(result, reserve.LIMIT)
        rows.append([*audit.category(text, done, True), len(result["tokens"]), done])
    return rows


def generation(engine, direct, prompts):
    # Replay the prefix of each ordinary path with a reserved final answer slot.
    replies = engine.complete(prompts, v.h.BUDGET)
    immediate = direct_reply(direct, [ps + reserve.END for ps in prompts])
    rows = []
    pending = []
    for i, (ps, reply) in enumerate(zip(prompts, replies, strict=True)):
        text, _, done = engine.decode(reply, v.h.BUDGET)
        tokens = reply["tokens"]
        native = [*audit.category(text, done, 35 in tokens), len(tokens), done]
        state, prefix = reserve.split(tokens)
        rows.append(
            {FREE: native, EMPTY: immediate[i], RESERVED: native, "state": state}
        )
        if state != "closed":
            pending.append(
                (
                    i,
                    ps + prefix + reserve.END,
                    len(prefix) + int(state == "early") + len(reserve.END),
                )
            )
    if pending:
        new = direct_reply(direct, [ps for _, ps, _ in pending])
        for (i, _, used), response in zip(pending, new, strict=True):
            response[2] += used
            rows[i][RESERVED] = response
    return rows


def validate(rows, original=None):
    if len(rows) != v.COUNT:
        raise ValueError("Unpaired generation")
    if original is not None and [x[FREE] for x in rows] != original:
        raise ValueError("Uncontrolled generation did not replay")
    for rec in rows:
        state = rec["state"]
        if state not in ("closed", "early", "limit") or (
            state == "closed" and rec[RESERVED] != rec[FREE]
        ):
            raise ValueError("Wrong restart")
        for key in MODES:
            kind, answer, n, done = rec[key]
            if (
                type(done) is not bool
                or type(n) is not int
                or not 1 <= n <= (reserve.LIMIT if key == EMPTY else v.h.BUDGET)
                or kind not in audit.INVALID + audit.CLEAN
                or (kind == "timeout") != (not done)
                or (
                    answer not in ("YES", "NO") if kind in audit.CLEAN else answer != ""
                )
            ):
                raise ValueError("Invalid independently scored reply")
        if state == "early" and not (
            rec[FREE][3] and rec[FREE][2] <= reserve.CAP and rec[FREE][0] == "no-close"
        ):
            raise ValueError("Unexpected early ending")
        if state == "limit" and rec[FREE][2] < reserve.CAP:
            raise ValueError("Short capped path")
        if state != "closed":
            spent = rec[FREE][2] if state == "early" else reserve.CAP
            if not 1 <= rec[RESERVED][2] - spent - len(reserve.END) <= reserve.LIMIT:
                raise ValueError("Invalid answer budget")


def checked(k, setting, file=None):
    doc = v.m.load(file or marker(k, setting), config(k, setting))
    validate(doc["rows"], audit.checked(k)["rows"] if setting == PLAIN else None)
    if not 0 < doc["seconds"] < 1e6 or doc["buffers"] != v.direct.budgets(
        marker(k, setting).with_suffix(".log").read_text(errors="replace"),
        k,
        adapter=False,
    ):
        raise ValueError("Different resource records")
    return doc


def run(k, setting):
    dest = marker(k, setting)
    if dest.exists():
        return checked(k, setting)
    cfg = config(k, setting)
    prompts = ids()[setting]
    path = v.net.model(k)
    if checksum(path) != cfg["base"]["model"]:
        raise ValueError("Changed model")
    start = monotonic()
    rows = []
    logfile = dest.with_suffix(".log")
    with (
        logfile.open("w") as log,
        live.server(
            path,
            str(v.runtime.SERVER),
            slots=live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=None,
        ) as client,
    ):
        live.pr.check_template(client)
        engine = live.pr.Portable(client, live.BATCH, "deliberating")
        direct = live.pr.Portable(client, live.BATCH, "direct")
        for j in range(0, len(prompts), live.BATCH):
            rows.extend(generation(engine, direct, prompts[j : j + live.BATCH]))
            print("Answer policies", k, setting, len(rows), flush=True)
    if checksum(path) != cfg["base"]["model"]:
        raise ValueError("Changed model")
    doc = {
        "rows": rows,
        "seconds": monotonic() - start,
        "buffers": v.direct.budgets(
            logfile.read_text(errors="replace"), k, adapter=False
        ),
    }
    v.m.save(dest, cfg, doc, lambda tmp: checked(k, setting, tmp))
    print("Verified paired answer conditions", k, setting, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "thought-boundary-encode",
        TOKENS,
        ("./torch-run", "dense_answer_boundary.py", "encode"),
        (v.TOKENS,),
    )
    for k in audit.ORDER:
        for setting in (NATIVE, PLAIN):
            yield Work(
                "thought-boundary-" + k + "-" + setting,
                marker(k, setting),
                (*v.net.n.job().command[:-1], "dense_answer_boundary.py", k, setting),
                (TOKENS, audit.marker(k)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["encode"]:
            tokenize()
        else:
            run(*sys.argv[1:])
