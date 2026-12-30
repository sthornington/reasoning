"""Independent deliberating teacher and unassisted student on paired presentations."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_alias as s
import dense_trial as t
from binding_portable import checksum
from infer import path_for
from inquiry import write
from skills_probe import digest
from width_study import read

L = t.L
TEACHER = "teacher"
STUDENT = "student"
TOKENS = s.ROOT / "tokens.json"


def marker(role):
    if role not in (TEACHER, STUDENT):
        raise ValueError(role)
    return s.ROOT / (role + ".json")


def prompts():
    return [(s.g.DIRECT, text) for uid, text, label in s.checked()]


def ids(file=TOKENS):
    data = read(file)
    ps = prompts()
    if data["digest"] != digest((ps, data["ids"])) or len(set(ps)) != 136:
        raise ValueError("Wrong question tokens")
    return dict(zip(ps, data["ids"], strict=True))


def prepare():
    if TOKENS.exists():
        ids()
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        L.LAB / L.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    L.pr.verified_inputs(tok)
    ps = prompts()
    tokens = L.pr.tokenize(tok, ps)["deliberating"]
    tmp = TOKENS.with_suffix(".pending")
    write(tmp, {"ids": tokens, "digest": digest((ps, tokens))})
    ids(tmp)
    tmp.replace(TOKENS)


def config(role):
    marker(role)
    doc = read(s.SEAL)
    plan = {
        "source": checksum(Path(__file__)),
        "seal": doc["digest"],
        "role": role,
        "budget": L.BUDGET,
        "model": doc["registration"][role],
    }
    if role == TEACHER:
        if path_for(role).name != plan["model"]:
            raise ValueError("Wrong teacher")
        return dict(plan, batch=24, mode="ordinary")
    base = t.config(t.d.PACKED, "reserve")
    if base["model"] != plan["model"]:
        raise ValueError("Wrong recipient")
    return dict(
        plan,
        batch=L.BATCH,
        mode="reserve",
        inputs=read(TOKENS)["digest"],
        runtime=base["runtime"],
        controller=base["controller"],
    )


def checked(role, file=None, *, partial=False):
    doc = read(file or marker(role))
    cfg = config(role)
    rows = doc["rows"]
    panel = s.checked()
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(rows)
        or len(rows) > len(panel)
        or (len(rows) < len(panel) and (not partial or len(rows) % cfg["batch"]))
    ):
        raise ValueError("Changed inference")
    states = {"native"} if role == TEACHER else {"closed", "limit", "early"}
    for (uid, text, gold), (key, answer, n, done, state, elapsed) in zip(
        panel[: len(rows)], rows, strict=True
    ):
        if (
            key != uid
            or type(n) is not int
            or not 1 <= n <= cfg["budget"]
            or type(done) is not bool
            or not isinstance(answer, str)
            or (not done and answer)
            or state not in states
            or not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise ValueError("Mismatched inference")
    return rows


def run(role):
    dest = marker(role)
    if dest.exists():
        checked(role)
        return
    cfg = config(role)
    questions = s.checked()
    ps = prompts()
    kwargs = (
        {}
        if role == TEACHER
        else {
            "prompt_ids": ids(),
            "model_path": t.d.model(t.d.PACKED),
            "executable": t.search.c.m.runtime.SERVER,
            "run_log": dest.with_suffix(".log"),
        }
    )
    tmp = dest.with_suffix(".partial")
    rows = checked(role, tmp, partial=True) if tmp.exists() else []
    if len(rows) < len(ps):
        with L.runner(cfg, **kwargs) as generate:
            for i in range(len(rows), len(ps), cfg["batch"]):
                batch = ps[i : i + cfg["batch"]]
                start = monotonic()
                answers = generate(batch)
                duration = monotonic() - start
                for (uid, text, gold), v in zip(
                    questions[i : i + len(batch)], answers, strict=True
                ):
                    rows.append(
                        [
                            uid,
                            v.text.strip() if v.done else "",
                            v.tokens,
                            v.done,
                            v.state,
                            duration / len(batch),
                        ]
                    )
                pending = dest.with_suffix(".pending")
                write(pending, {"config": cfg, "rows": rows, "digest": digest(rows)})
                pending.replace(tmp)
                print(role, len(rows), flush=True)
    checked(role, tmp)
    tmp.replace(dest)


def jobs():
    from campaign import Work

    yield s.job()
    yield Work(
        "alias-tokens",
        TOKENS,
        ("./torch-run", "dense_alias_direct.py", "tokens"),
        (s.SEAL,),
    )
    yield Work(
        "alias-teacher",
        marker(TEACHER),
        ("./vllm-run", "memory_watch.py", "dense_alias_direct.py", TEACHER),
        (s.SEAL, TOKENS),
    )
    yield Work(
        "alias-student",
        marker(STUDENT),
        (*t.d.job().command[:-2], "dense_alias_direct.py", STUDENT),
        (s.SEAL, TOKENS, marker(TEACHER)),
    )


if __name__ == "__main__":
    if sys.argv[1] == "tokens":
        prepare()
    else:
        run(sys.argv[1])
