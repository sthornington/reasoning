"""Unrestricted first attempts on the final cross-width questions, up to 768 tokens."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_cross_trial as trial
import dense_trial as common
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

live = common.L
c = trial.cases
ROOT = c.ROOT / "free"
TOKENS = ROOT / "inputs.json"
TEACHER = "teacher"
DISTILLED = ("causal", "full", "contrast", "shuffle")
FINAL = "restore"
ORDER = (TEACHER, *trial.ORDER, *DISTILLED, FINAL)


def width(k):
    if k in DISTILLED or k == FINAL:
        return trial.SMALL
    return trial.width(k)


def adapter(k):
    if k in DISTILLED:
        import dense_super_fit as super_fit

        return super_fit.path(k)
    return trial.adapter(k) if k != FINAL else None


def extra(k):
    if k in DISTILLED:
        import dense_super_fit as super_fit

        return super_fit.checked()[k]
    return trial.fit.checked()["files"].get(k, {"bytes": 0, "params": 0})


def marker(k):
    if k not in ORDER:
        raise ValueError("Invalid file")
    return ROOT / (k + ".json")


def prompts():
    return [(c.SYSTEM, x.prompt) for x in c.items(c.TEST)]


def ids(file=TOKENS):
    doc = read(file)
    ps = prompts()
    if (
        len(set(ps)) != 192
        or digest((ps, doc["ids"])) != doc["digest"]
        or doc["seal"] != digest(read(c.SEAL))
    ):
        raise ValueError("Question tokens changed")
    return dict(zip(ps, doc["ids"], strict=True))


def tokenize():
    if TOKENS.exists():
        ids()
        return
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    ps = prompts()
    values = live.pr.tokenize(tok, ps)["deliberating"]
    tmp = TOKENS.with_suffix(".pending")
    write(
        tmp,
        {"ids": values, "digest": digest((ps, values)), "seal": digest(read(c.SEAL))},
    )
    ids(tmp)
    tmp.replace(TOKENS)


def config(k):
    marker(k)
    base = {
        "program": checksum(Path(__file__)),
        "registration": digest(read(c.SEAL)),
        "budget": live.BUDGET,
        "prompts": digest(prompts()),
    }
    if k == TEACHER:
        return dict(base, role=k, batch=24, mode="ordinary", model=live.model_id(k))
    cfg = trial.config(trial.SMALL if k in DISTILLED or k == FINAL else k)
    runtime = common.search.c.m.runtime.checked()
    base.update(
        role="cross-" + k,
        mode="reserve",
        batch=live.BATCH,
        model=cfg["deployment"]["model"],
        runtime=runtime,
        inputs=read(TOKENS)["digest"],
        controller=[live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
    )
    if adapter(k):
        base.update(adapter=extra(k)["sha256"])
    return base


def verify(doc, cfg, partial=False):
    data = doc["data"]
    rows = data["rows"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or len(rows) > 192
        or (len(rows) < 192 and (not partial or len(rows) % cfg["batch"]))
    ):
        raise ValueError("Unverified direct evaluation")
    states = ("native",) if cfg["role"] == TEACHER else ("closed", "early", "limit")
    for i, (idx, answer, used, done, state, time) in enumerate(rows):
        if (
            idx != i
            or not isinstance(answer, str)
            or type(done) is not bool
            or not done
            and answer
            or type(used) is not int
            or not 1 <= used <= cfg["budget"]
            or state not in states
            or not 0 < time < math.inf
        ):
            raise ValueError("Invalid direct response")
    return data


def checked(k, file=None):
    result = verify(read(file or marker(k)), config(k))
    if k != TEACHER and (
        budgets(
            marker(k).with_suffix(".log").read_text(errors="replace"),
            k,
            adapter=bool(adapter(k)),
        )
        != result["buffers"]
    ):
        raise ValueError("Unexpected buffers")
    if k in (trial.RESET, FINAL):
        old = checked(trial.SMALL)
        if any(
            a[:-1] != b[:-1] for a, b in zip(result["rows"], old["rows"], strict=True)
        ):
            raise ValueError("Direct answers failed rollback")
    return result


def run(k):
    dest = marker(k)
    if dest.exists():
        checked(k)
        return
    cfg = config(k)
    temp = dest.with_suffix(".partial")
    pending = dest.with_suffix(".pending")
    log = dest.with_suffix(".log")
    data = verify(read(temp), cfg, True) if temp.exists() else {"rows": []}
    rows = data["rows"]
    ps = prompts()
    kwargs = (
        {}
        if k == TEACHER
        else {
            "prompt_ids": ids(),
            "run_log": log,
            "adapter": adapter(k),
            "executable": common.search.c.m.runtime.SERVER,
            "model_path": trial.net.model(width(k)),
        }
    )
    if len(rows) < len(ps):
        with live.runner(cfg, **kwargs) as generate:
            for start in range(len(rows), len(ps), cfg["batch"]):
                batch = ps[start : start + cfg["batch"]]
                before = monotonic()
                results = generate(batch)
                elapsed = monotonic() - before
                if len(batch) != len(results):
                    raise ValueError("Incomplete batch")
                rows.extend(
                    [
                        start + j,
                        v.text.strip() if v.done else "",
                        v.tokens,
                        v.done,
                        v.state,
                        elapsed / len(batch),
                    ]
                    for j, v in enumerate(results)
                )
                doc = {"config": cfg, "data": data, "digest": digest(data)}
                verify(doc, cfg, True)
                write(pending, doc)
                pending.replace(temp)
                print("Independent replies", k, len(rows), flush=True)
    if k != TEACHER:
        data["buffers"] = budgets(
            log.read_text(errors="replace"), k, adapter=bool(adapter(k))
        )
    trial.study.save(dest, cfg, data, lambda f: checked(k, f))
    temp.unlink(missing_ok=True)


def jobs():
    from campaign import Work

    yield Work(
        "cross-encode",
        TOKENS,
        ("./torch-run", "dense_cross_direct.py", "encode"),
        (c.SEAL,),
    )
    import dense_super_fit as super_fit

    if set(super_fit.ARMS) != set(DISTILLED):
        raise ValueError("Missing 120B transfer comparison")
    prev = trial.marker(trial.RESET)
    for k in ORDER:
        base = (
            ("./vllm-run", "memory_watch.py")
            if k == TEACHER
            else trial.net.n.job().command[:-1]
        )
        yield Work(
            "cross-free-" + k,
            marker(k),
            (*base, "dense_cross_direct.py", k),
            (prev, TOKENS, trial.fit.DONE)
            + ((super_fit.marker(trial.RESET),) if k in DISTILLED else ()),
        )
        prev = marker(k)


if __name__ == "__main__":
    if sys.argv[1] == "encode":
        tokenize()
    else:
        run(sys.argv[1])
