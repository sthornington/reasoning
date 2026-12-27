"""Sealed deduction tests and regression checks after standalone Q4 reload."""

import argparse
import fcntl
import time

import answer_reserve as deadline
import logic_fit as fit
import logic_groups as g
import logic_map as m
import logic_patch as patch
import logic_teacher as teacher
import portable_reasoning as pr
import precision_trial as trials
import route_interactive as tools
import trace_deploy as trace
from binding_portable import BINS, buffers, checksum, weights
from inquiry import write
from mac_core import server
from matched_width import FMT
from reasoning_guard import BATCH
from relay_study import protocol
from route_suffix import FINAL
from skills_probe import LAB, digest
from width_study import read

TOKENS = g.BASE / "prompts.json"
POLICIES = ("direct", "reserve")
VARIANTS = (
    "original",
    "paired",
    "salvage",
    "repeat",
    "ordinary",
    "random",
    "weak",
    "protected",
    "shrink",
    "key",
)


def model(role, variant):
    return m.MODELS[role] if variant == "original" else patch.name(role, variant)


def key(role, variant):
    if variant == "original":
        return trace.tag("source" if role == "parent" else "mixed_3072")
    return model(role, variant) + "-check"


def requests():
    return [(g.DIRECT, q.prompt) for q in g.panel("test")]


def make_tokens():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        LAB / m.MODELS["parent"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    pr.verified_inputs(tok)
    tokens = pr.tokenize(tok, requests())
    write(TOKENS, {"ids": tokens, "digest": digest((requests(), tokens))})


def checked_inputs():
    data = read(TOKENS)
    if (
        data["digest"] != digest((requests(), data["ids"]))
        or set(data["ids"]) != set(pr.MODES)
        or any(len(rows) != len(requests()) for rows in data["ids"].values())
    ):
        raise ValueError("Changed sealed inputs")
    return data


def verify_source(role, variant):
    if variant == "original":
        return m.validate(read(m.MARKER))["spec"]["models"][role]
    info = patch.checked(role, variant)
    if read(patch.marker(role, variant)) != info:
        raise ValueError("Changed logic edit")
    return info["model"]


def prepare(role, variant):
    label = model(role, variant)
    fp = verify_source(role, variant)
    with (LAB / label / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, meta = weights(label, FMT)
        if meta["source"] != fp:
            raise ValueError("Export mismatch")
        print(label, meta["bytes"], flush=True)


def config(role, variant):
    info = pr.export_info(model(role, variant), FMT)
    source = pr.export_info(m.MODELS[role], FMT)
    if (
        info["source"] != verify_source(role, variant)
        or info["parameters"] != source["parameters"]
    ):
        raise ValueError("Changed student")
    return {
        **tools.setup("base-q4"),
        "model": info["sha256"],
        "weights": info,
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def path(role, variant, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown deadline")
    return g.BASE / model(role, variant) / (policy + ".json")


def spec(role, variant, policy):
    return {
        "model": config(role, variant)["weights"],
        "panel": g.identity("test"),
        "inputs": checked_inputs()["digest"],
        "slots": BATCH,
        "policy": policy,
        "limit": teacher.BUDGET if policy == "reserve" else pr.MODES["direct"],
        "markers": [deadline.CAP, deadline.END, deadline.LIMIT],
        "version": 1,
    }


def checked(data, meta):
    rows = data["rows"]
    if (
        data["spec"] != meta
        or data["digest"] != digest(rows)
        or set(data["buffers"]) != {"model", "compute", "KV"}
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Unverified logic deployment")
    for q, (uid, text, n, done) in zip(g.panel("test"), rows, strict=True):
        if (
            q.uid != uid
            or not 0 < n <= meta["limit"]
            or type(done) is not bool
            or not isinstance(text, str)
            or (not done and text)
        ):
            raise ValueError("Invalid generation")
    return teacher.metrics(g.panel("test"), [r[1] for r in rows])


def measure(role, variant, policy):
    meta = spec(role, variant, policy)
    file = LAB / model(role, variant) / "portable" / (FMT + ".gguf")
    if checksum(file) != meta["model"]["sha256"]:
        raise ValueError("Changed deployment")
    dest = path(role, variant, policy)
    dest.parent.mkdir(parents=True, exist_ok=True)
    log = dest.with_suffix(".log")
    tokens = checked_inputs()["ids"]
    panel = g.panel("test")
    rows = []
    with (
        log.open("w") as stream,
        server(
            file,
            str(BINS / "llama-server"),
            slots=BATCH,
            show_buffers=True,
            log=stream,
            context_per_slot=pr.CONTEXT,
        ) as client,
    ):
        pr.check_template(client)
        long = pr.Portable(client, BATCH, "deliberating")
        direct = pr.Portable(client, BATCH, "direct")
        start = time.monotonic()
        for i in range(0, len(panel), BATCH):
            group = panel[i : i + BATCH]
            if policy == "reserve":
                replies = deadline.generate(
                    long, direct, tokens["deliberating"][i : i + BATCH]
                )
                values = [(x.text, x.tokens, x.done) for x in replies]
            else:
                raw = direct.complete(tokens["direct"][i : i + BATCH], meta["limit"])
                values = [direct.decode(x, meta["limit"]) for x in raw]
            for q, (text, n, done) in zip(group, values, strict=True):
                consumed = n + int(done and policy == "direct")
                rows.append([q.uid, text.strip() if done else "", consumed, done])
            print(role, variant, policy, len(rows), flush=True)
        elapsed = time.monotonic() - start
    usage = buffers(log.read_text(errors="replace"))
    data = {
        "spec": meta,
        "rows": rows,
        "seconds": elapsed,
        "buffers": usage,
        "digest": digest(rows),
    }
    checked(data, meta)
    if checksum(file) != meta["model"]["sha256"]:
        raise ValueError("Changed deployment")
    write(dest, data)


def run(role, variant, policy):
    if policy == "export":
        prepare(role, variant)
    elif policy == "regression":
        if variant == "original":
            raise ValueError("Reuse the verified original")
        trials.deploy(
            key(role, variant), config(role, variant), model(role, variant), FMT
        )
    else:
        measure(role, variant, policy)


def jobs(*, coalesce=False):
    import live_reserve
    from campaign import Work

    yield Work(
        "logic-inputs",
        TOKENS,
        ("./torch-run", "logic_deploy.py", "inputs"),
        (pr.TOKENS,),
    )
    for variant in VARIANTS:
        if variant == "key" and coalesce and fit.duplicate_control():
            continue
        for role in ("small", "parent"):
            label = model(role, variant)
            body = ("logic_deploy.py", role, variant)
            output = LAB / label / "portable" / (FMT + ".json")
            tag = f"logic-{role}-{variant}-"
            if variant != "original":
                if variant in fit.FITS:
                    yield fit.job(role, variant)
                yield from patch.jobs(role, variant)
                yield Work(
                    tag + "export",
                    output,
                    ("python3", "-u", *body, "export"),
                    (patch.marker(role, variant),),
                )
            for policy in POLICIES:
                yield Work(
                    tag + policy,
                    path(role, variant, policy),
                    (
                        "flock",
                        ".local/gpu.lock",
                        "python3",
                        "-u",
                        "memory_watch.py",
                        *body,
                        policy,
                    ),
                    (output, m.MARKER, TOKENS, tools.done("base-q4")),
                )
            if variant != "original":
                yield Work(
                    tag + "regression",
                    tools.done(key(role, variant)),
                    (
                        "flock",
                        ".local/gpu.lock",
                        ".local/research-tools/bin/python",
                        "-u",
                        "memory_watch.py",
                        *body,
                        "regression",
                    ),
                    (
                        path(role, variant, "direct"),
                        pr.TOKENS,
                        tools.done(key(role, "original")),
                    ),
                )
                yield from live_reserve.trials([(f"logic-{role}-{variant}", "reserve")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("inputs", *m.MODELS))
    parser.add_argument("variant", nargs="?", choices=VARIANTS)
    parser.add_argument(
        "action", nargs="?", choices=(*POLICIES, "export", "regression")
    )
    args = parser.parse_args()
    if args.role == "inputs":
        make_tokens()
    else:
        run(args.role, args.variant, args.action)
