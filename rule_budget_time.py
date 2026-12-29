"""Recheck full logic and rule families at two cutoffs with unforced stopping."""

import math
import sys
import time
from collections import defaultdict

import rule_budget_panel as panel
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t, live = panel.t, panel.h.live
ROOT = panel.ROOT / "time"
TEACHER = panel.TEACHER
ROLES = (TEACHER, panel.PARENT, t.handoff.PARENT, *t.handoff.ARMS)
DOMAINS = ("logic", "rule")
LIMITS = (768, 2304)
CONTEXT = 3072
BATCH = 16


def tasks():
    cases = [v for v in panel.panel()[0] if v.domain in DOMAINS]
    if (
        any(sum(q.domain == k for q in cases) != 16 for k in DOMAINS)
        or len({q.uid for q in cases}) != 32
    ):
        raise ValueError("Incomplete reasoning subset")
    return cases


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown participant")
    return ROOT / (role + ".json")


def jobs():
    from campaign import Work

    for role in ROLES:
        deps = [panel.INPUTS, panel.marker(role)]
        if role == TEACHER:
            cmd = ("./vllm-run", "memory_watch.py")
        else:
            deps.append(marker(TEACHER))
            cmd = t.job(role, "fresh").command[:-3]
        yield Work(
            "rule-more-time-" + role,
            marker(role),
            (*cmd, "rule_budget_time.py", role),
            tuple(deps),
        )


def config(role):
    marker(role)
    earlier, _ = panel.checked(role)
    prior = earlier["plan"]
    if prior["budget"] != LIMITS[0]:
        raise ValueError("Changed baseline limit")
    return {
        "version": 1,
        "role": role,
        "model": prior["model"],
        "adapter": prior.get("adapter"),
        "prior": earlier["checksum"],
        "questions": digest(tasks()),
        "prompts": panel.PIN,
        "context": CONTEXT,
        "batch": BATCH,
        "limits": list(LIMITS),
        "runtime": prior.get("runtime"),
    }


def outcomes(cases, records, limit):
    if limit not in LIMITS:
        raise ValueError("Wrong cutoff")
    result = {
        domain: {"correct": set(), "wrong": set(), "unfinished": set(), "pairs": set()}
        for domain in DOMAINS
    }
    paired = defaultdict(list)
    seen = set()
    for q, r in zip(cases, records, strict=True):
        if q.uid != r["uid"] or q.uid in seen or q.domain != r["domain"]:
            raise ValueError("Question mismatch")
        seen.add(q.uid)
        duration = r["length"]
        if (
            type(duration) is not int
            or not 0 < duration <= LIMITS[-1]
            or type(r["done"]) is not bool
            or not isinstance(r["pred"], str)
            or not r["done"]
            and (r["pred"] or duration != LIMITS[-1])
        ):
            raise ValueError("Invalid stopping record")
        finished = r["done"] and duration <= limit
        good = finished and r["pred"].strip().casefold() == q.answer.casefold()
        status = "correct" if good else ("wrong" if finished else "unfinished")
        result[q.domain][status].add(q.uid)
        paired[q.domain, q.uid.rsplit("-", 1)[0]].append(good)
    for (domain, key), answers in paired.items():
        if len(answers) != 2:
            raise ValueError("Lost partner")
        if all(answers):
            result[domain]["pairs"].add(key)
    return result


def checked(role, path=None):
    doc = read(path or marker(role))
    cfg = config(role)
    data = doc["data"]
    if cfg != doc["config"] or doc["digest"] != digest(data):
        raise ValueError("Changed reasoning run")
    if not 0 < data["seconds"] < math.inf:
        raise ValueError("No runtime")
    expected = set() if role == TEACHER else {"model", "KV", "compute", "adapter"}
    if set(data["buffers"]) != expected or not all(
        0 < x < math.inf for x in data["buffers"].values()
    ):
        raise ValueError("Invalid allocation")
    cases = tasks()
    scores = {n: outcomes(cases, data["rows"], n) for n in LIMITS}
    if any(len(scores[n][k]["pairs"]) > 8 for k in DOMAINS for n in LIMITS):
        raise ValueError("Extra pairs")
    return data, scores


def student(role, cfg, inputs, collect):
    from compact_lora_trial import budgets

    study, _ = t.family(role)
    model = (
        t.anchor.m.layer_trial.file_info(t.anchor.MODEL)[0]
        if role == panel.PARENT
        else study.model(role)
    )
    adapter = study.path(role)
    if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
        raise ValueError("Changed file")
    filename = marker(role).with_suffix(".log")
    with (
        filename.open("w") as log,
        live.server(
            model,
            str(t.anchor.m.layer_trial.runtime.SERVER),
            slots=BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.pr.check_template(client)
        live.verify_adapter(client, adapter)
        portable = live.pr.Portable(client, BATCH, "deliberating")

        def batch(prompts):
            ids = [inputs[p] for p in prompts]
            if max(map(len, ids)) + LIMITS[-1] > CONTEXT:
                raise ValueError("Prompt too long")
            result = portable.complete(ids, LIMITS[-1], cache_prompt=False)
            replies = []
            for r in result:
                pred, _, done = portable.decode(r, LIMITS[-1])
                # Use the raw generation length including the stop token for both engines.
                replies.append((pred, r["tokens_predicted"], done))
            return replies

        collect(batch)
    if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
        raise ValueError("File changed in use")
    return budgets(filename.read_text(errors="replace"), role, adapter=True)


def run(role):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(role)
    inputs = panel.validate(read(panel.INPUTS))
    cases = tasks()
    data = {"rows": [], "seconds": 0.0, "buffers": {}}

    def collect(generate):
        for j in range(0, len(cases), BATCH):
            part = cases[j : j + BATCH]
            prompts = [(live.DIRECT, q.prompt) for q in part]
            start = time.monotonic()
            replies = generate(prompts)
            data["seconds"] += time.monotonic() - start
            for q, (text, n, done) in zip(part, replies, strict=True):
                data["rows"].append(
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "length": n,
                        "pred": text.strip() if done else "",
                        "done": done,
                    }
                )
            print("Native cutoff", role, len(data["rows"]), flush=True)

    if role == TEACHER:
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=CONTEXT, memory_fraction=0.695)
        engine.thinking = True
        collect(lambda prompts: engine.generate(prompts, LIMITS[-1]))
    else:
        data["buffers"] = student(role, cfg, inputs, collect)
    tmp = marker(role).with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(role, tmp)
    tmp.replace(marker(role))
    print("Verified", role, "matched stopping", flush=True)


def report():
    if not marker(TEACHER).is_file():
        return []
    rows = []
    costs = []
    references = None
    for role in ROLES:
        if not marker(role).is_file():
            continue
        data, scores = checked(role)
        if role == TEACHER:
            references = scores
        old = panel.checked(role)[0]
        prior = {r["uid"]: r for r in old["rows"]}
        for k in DOMAINS:
            before = {
                uid for uid, r in prior.items() if r["domain"] == k and r["correct"]
            }
            for n in LIMITS:
                now = scores[n][k]
                correct = now["correct"]
                teacher = references[n][k]["pairs"]
                pairs = now["pairs"]
                rows.append(
                    row(
                        role,
                        k,
                        n,
                        len(correct),
                        len(now["wrong"]),
                        len(now["unfinished"]),
                        len(pairs),
                        len(teacher & pairs),
                        len(teacher - pairs),
                        len(pairs - teacher),
                        len(correct - before),
                        len(before - correct),
                    )
                )
        costs.append(
            row(
                role,
                sum(r["length"] for r in data["rows"]),
                f"{data['seconds']:.2f}",
                "—" if role == TEACHER else f"{sum(data['buffers'].values()):,.2f}",
            )
        )
    return [
        "### Did extra time recover reasoning pairs?",
        "",
        "The [follow-up](ACTIVATIONS.md#did-the-reasoning-limit-hide-the-teachers-performance) covers all 16 logic and 16 rule questions. The teacher ran out of tokens in these categories on the first draw. Here each model controls when it stops. The two cutoffs use the same generation including the stop token. An answer completed after token 768 counts as unfinished at the first cutoff.",
        "",
        "Correct, Wrong and Unfinished count individual answers. Pairs requires both correct. Kept, Missed and Extra compare pairs with the 120B teacher at the same cutoff. Gained and Lost compare individual answers to the original 768-token run. The context window, batch size and student stopping policy changed between runs.",
        "",
        "| File | Skill | Cutoff | Correct | Wrong | Unfinished | Pairs | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Total generated tokens and generation seconds cover the longer run. Server allocations are for students only.",
        "",
        "| File | Tokens | Seconds | MiB |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
