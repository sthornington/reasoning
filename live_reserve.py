"""Evaluate a live 768-token answer policy and an ordinary decode on new problem pairs."""

import argparse
import itertools
import math
import random
import time
from contextlib import contextmanager, nullcontext
from functools import lru_cache

import answer_reserve as reserve
import block_cut as cut
import card_focus
import channel_deploy as ranked
import code_fit as codes
import contrast_width as contrast
import ffn_order
import ffn_residual
import ffn_response
import logic_patch
import next_lookup
import norm_transfer as gains
import portable_reasoning as pr
import prefix_fit
import second_width as slim
import selective_deploy as selective
import source_map as routing
import source_order as layout
import trained_order as trained
from binding_portable import BINS, buffers, checksum
from cognition import DIRECT, GAME, play, puzzles
from drift_fit import SOURCE
from inquiry import write
from mac_core import server, verify_adapter
from matched_width import FMT, name
from reasoning_guard import BATCH, ROOT, expected_id, grids, questions
from rolling_tasks import KINDS, panel
from skills_probe import LAB, Case, digest
from teacher_report import paired_questions, scores
from width_study import read

STUDY = ROOT / "live-answer"
INPUTS = STUDY / "inputs.json"
PINNED = "49ee31bb99e7a45059aadbd5b92212f81c801cabfe08ee1b35c340af4fbb3dda"
SEED = 916042
BUDGET = reserve.BUDGET
STUDENTS = {"core": name("core"), "small": SOURCE}
LABELS = {"teacher": "120B", "core": "3.22B Q4", "small": "1.96B Q4"}
MODES = ("ordinary", "reserve")
# Freeze the precision comparisons before seeing their first development sweep.
PRECISION = {
    "wide": "3.43B Q4",
    "aligned": "3.43B aligned Q2",
    "mapped": "3.43B mapped",
    "random": "3.43B random",
    "weak": "3.43B weak",
    "shuffled": "3.43B shuffled Q2",
    **{"order-" + k: "3.43B Q2 " + v for k, v in ffn_order.ARMS.items()},
    **{"order-" + k: "3.43B Q2 " + v for k, v in ffn_response.FITS.items()},
}
LABELS.update(PRECISION)
STUDENTS.update(dict.fromkeys(PRECISION, name("wide")))
LOGIC = {
    f"logic-{role}-{arm}": (role, arm)
    for role in ("parent", "small")
    for arm in logic_patch.VARIANTS
}
STUDENTS.update({k: logic_patch.name(*v) for k, v in LOGIC.items()})
PREFIX = {"prefix-" + k: k for k in prefix_fit.ARMS}
STUDENTS.update({k: prefix_fit.name(arm) for k, arm in PREFIX.items()})
REPAIR = {"repair-" + k: k for k in ffn_residual.ARMS}
STUDENTS.update(dict.fromkeys(REPAIR, ffn_residual.SOURCE))
NARROW = {"narrow-" + k: k for k in contrast.STUDIES}
STUDENTS.update({k: contrast.w.name(arm) for k, arm in NARROW.items()})
STUDENTS.update({k: selective.edit.name(*v) for k, v in selective.ROLES.items()})


STUDENTS.update(dict.fromkeys(trained.KEYS, trained.SOURCE))
STUDENTS.update(dict.fromkeys(codes.KEYS, trained.SOURCE))
STUDENTS.update(dict.fromkeys(routing.KEYS, trained.SOURCE))
STUDENTS.update(dict.fromkeys(layout.KEYS, trained.SOURCE))
STUDENTS.update(dict.fromkeys(cut.ALL, trained.SOURCE))
COMMANDS = ("cmd-tight", "cmd-contrast")
FOCUS = card_focus.TRAINED
ADAPTED = {
    **{k: gains.cmd.LABELS[k] for k in COMMANDS},
    **gains.FILES,
    **FOCUS,
    **slim.FILES,
    **ranked.FILES,
    **next_lookup.FILES,
}
STUDENTS.update(dict.fromkeys(ADAPTED, trained.SOURCE))


def portable_format(role):
    if (
        role in trained.KEYS
        or role in codes.KEYS
        or role in routing.KEYS
        or role in layout.KEYS
        or role in cut.ALL
        or role in ADAPTED
    ):
        return role
    if role not in STUDENTS:
        raise ValueError("Unknown portable checkpoint")
    if role in REPAIR:
        return ffn_residual.fmt(REPAIR[role])
    if role.startswith("order-"):
        arm = role.removeprefix("order-")
        if arm in ffn_response.FITS:
            return ffn_response.fmt(arm)
        return ffn_order.fmt(arm)
    return "budget-" + role if role in PRECISION and role != "wide" else FMT


def model_id(role):
    if role == "teacher":
        return expected_id(role)
    info = pr.export_info(STUDENTS[role], portable_format(role))
    if role in PRECISION:
        import bit_deploy

        if info != bit_deploy.config(role)["weights"]:
            raise ValueError("Wrong precision checkpoint")
    if role in LOGIC:
        import logic_deploy

        if info != logic_deploy.config(*LOGIC[role])["weights"]:
            raise ValueError("Wrong logic checkpoint")
    if role in PREFIX:
        import prefix_deploy

        if info != prefix_deploy.config(PREFIX[role])["weights"]:
            raise ValueError("Wrong conditional checkpoint")
    if role in NARROW:
        import trace_deploy

        if info != trace_deploy.config(NARROW[role])["weights"]:
            raise ValueError("Different calibrated model")
    if (
        role in selective.ROLES
        and info != selective.config(*selective.ROLES[role])["weights"]
    ):
        raise ValueError("Changed activation fit")
    return info["sha256"]


@lru_cache(maxsize=1)
def fresh():
    cases = panel(SEED, "eval", dict.fromkeys(KINDS, 4))
    cases.extend(Case(f"{k}-{uid}", k, q, a) for k, uid, q, a in puzzles(SEED + 1, 16))
    cases.extend(grids(SEED + 2))
    qs = [Case("live-" + q.uid, q.domain, q.prompt, q.answer) for q in cases]
    if (
        len(qs) != 224
        or len({v.uid for v in qs}) != 224
        or len({v.prompt for v in qs} - {q.prompt for q in questions()}) != 224
    ):
        raise ValueError("Repeated question")
    for a, b in zip(qs[::2], qs[1::2], strict=True):
        if a.uid[:-1] != b.uid[:-1] or a.domain != b.domain or a.answer == b.answer:
            raise ValueError("Broken pair")
    return qs


def layouts():
    rng = random.Random(SEED + 3)
    return [
        (keys, "".join(lamps), "".join(rng.sample("123", 3)))
        for keys in ("JRW", "CEV", "FMZ", "GHK")
        for lamps in itertools.permutations("123")
    ]


def make_inputs():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        LAB / STUDENTS["core"] / "model", fix_mistral_regex=True, local_files_only=True
    )
    pr.verified_inputs(tok)
    ps = pr.prompts(fresh(), layouts())
    ids = pr.tokenize(tok, ps)["deliberating"]
    if digest((ps, ids)) != PINNED:
        raise ValueError("Changed tokenizer or fresh test")
    write(INPUTS, {"digest": PINNED, "ids": ids})


def cached():
    data = read(INPUTS)
    ps = pr.prompts(fresh(), layouts())
    if data["digest"] != PINNED or data["digest"] != digest((ps, data["ids"])):
        raise ValueError("Changed question inputs")
    return data["digest"], dict(zip(ps, data["ids"], strict=True))


def path(role, mode):
    if (
        (role not in LABELS and role not in STUDENTS)
        or (role not in LABELS and mode != "reserve")
        or mode not in MODES
        or (role == "teacher" and mode != "ordinary")
    ):
        raise ValueError("Unknown deployable policy")
    return STUDY / f"{role}-{mode}.json"


def spec(role, mode):
    path(role, mode)
    leader = role == "teacher"
    return {
        "version": 1,
        "role": role,
        "mode": mode,
        "budget": BUDGET,
        "batch": 24 if leader else BATCH,
        "inputs": cached()[0],
        "cases": digest(fresh()),
        "layouts": digest((GAME, layouts())),
        "controller": [reserve.CAP, reserve.END, reserve.LIMIT],
        "model": model_id(role),
    }


@contextmanager
def runner(
    plan,
    *,
    prompt_ids=None,
    run_log=None,
    model_path=None,
    executable=None,
    adapter=None,
    profile=None,
    teacher_engine=None,
    work_signatures=None,
    work_cap=None,
):
    if work_cap is not None and (
        plan["mode"] != "reserve"
        or plan["role"] == "teacher"
        or plan["controller"] != [work_cap, reserve.END, reserve.LIMIT]
        or work_signatures is not None
    ):
        raise ValueError("Incompatible work allowance")
    if profile is not None and adapter is None:
        raise ValueError("A request profile requires a resident adapter")
    role = plan["role"]
    if teacher_engine is not None and (
        role != "teacher" or "native_checkpoint" in plan
    ):
        raise ValueError(
            "Cannot substitute the teacher for a student or native checkpoint"
        )
    if (adapter is not None) != ("adapter" in plan) or (
        adapter is not None
        and (role == "teacher" or checksum(adapter) != plan["adapter"])
    ):
        raise ValueError("Wrong adapter")
    if role == "teacher" and "native_checkpoint" in plan:
        import writer_reference

        with writer_reference.runner(plan) as generate:
            yield generate
        return
    if role == "teacher":
        from teach_large import LargeTeacher

        t = (
            teacher_engine
            if teacher_engine is not None
            else LargeTeacher(context=1536, memory_fraction=0.695)
        )
        t.thinking = True
        yield lambda qs: [
            reserve.Reply(text, n, done, "native")
            for text, n, done in t.generate(qs, BUDGET)
        ]
        return
    gguf = model_path or LAB / STUDENTS[role] / "portable" / (
        portable_format(role) + ".gguf"
    )
    if checksum(gguf) != plan["model"]:
        raise ValueError("Changed checkpoint")
    logfile = (
        path(role, plan["mode"]).with_suffix(".log") if run_log is None else run_log
    )
    with (
        logfile.open("w") as log,
        server(
            gguf,
            str(executable or BINS / "llama-server"),
            slots=BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        pr.check_template(client)
        if adapter is not None:
            verify_adapter(client, adapter)
        with profile(client) if profile is not None else nullcontext(client) as active:
            engine = pr.Portable(active, BATCH, "deliberating")
            direct = pr.Portable(active, BATCH, "direct")
            engine.ids = cached()[1] if prompt_ids is None else prompt_ids

            def batch(qs):
                if plan["mode"] == "reserve":
                    inputs = [engine.ids[p] for p in qs]
                    if work_cap is not None:
                        return reserve.generate(engine, direct, inputs, cap=work_cap)
                    if work_signatures is None:
                        return reserve.generate(engine, direct, inputs)
                    traces = []
                    replies = reserve.generate(engine, direct, inputs, traces=traces)
                    work_signatures.extend(
                        work_signature(v, r.state)
                        for v, r in zip(traces, replies, strict=True)
                    )
                    return replies
                return [
                    reserve.Reply(text, n + int(done), done, "native")
                    for text, n, done in engine.generate(qs, BUDGET)
                ]

            yield batch
        if adapter is not None:
            verify_adapter(client, adapter)
            if checksum(adapter) != plan["adapter"]:
                raise ValueError("Changed adapter")
    if checksum(gguf) != plan["model"]:
        raise ValueError("Model changed")


def work_signature(tokens, state):
    """Keep only length and digest for voluntary work, with no task-specific inputs."""
    if state in ("limit", "early"):
        return None
    if state != "closed" or 35 not in tokens:
        raise ValueError("Missing work boundary")
    work = tokens[: tokens.index(35)]
    return [len(work), digest(work)]


class Timed:
    def __init__(self, batch, size, calls):
        self.batch = batch
        self.size = size
        self.calls = calls

    def generate(self, inputs, budget):
        if budget != BUDGET:
            raise ValueError("Unexpected budget")
        answers = []
        for i in range(0, len(inputs), self.size):
            qs = inputs[i : i + self.size]
            start = time.monotonic()
            out = self.batch(qs)
            elapsed = time.monotonic() - start
            if len(out) != len(qs):
                raise ValueError("Incomplete replies")
            self.calls.append([elapsed, [[r.tokens, r.state] for r in out]])
            answers.extend((r.text, r.tokens, r.done) for r in out)
        return answers


def check(data, plan):
    return check_panel(data, plan, fresh(), layouts())


def check_panel(data, plan, qs, games):
    if data["plan"] != plan or data["checksum"] != digest(
        {k: v for k, v in data.items() if k != "checksum"}
    ):
        raise ValueError("Unmatched live panel")
    hits = scores(data, qs)
    pairs, groups = paired_questions(qs, hits)
    tokens = []
    states = {"closed", "limit", "early"} if plan["mode"] == "reserve" else {"native"}
    for elapsed, items in data["calls"]:
        if (
            not math.isfinite(elapsed)
            or elapsed <= 0
            or not 1 <= len(items) <= plan["batch"]
        ):
            raise ValueError("Invalid batch")
        for n, s in items:
            if (
                s not in states
                or type(n) is not int
                or not 1 <= n <= BUDGET
                or (s == "limit" and n <= reserve.CAP + len(reserve.END))
            ):
                raise ValueError("Unmatched response budget")
            tokens.append(n)
    for q, r, n in zip(qs, data["rows"], tokens[: len(qs)], strict=True):
        if q.uid != r["uid"] or r["length"] != n or (not r["done"] and r["pred"]):
            raise ValueError("Incorrect response accounting")
    for i, (g, (keys, mapping, target)) in enumerate(
        zip(data["games"], games, strict=True)
    ):
        moves = g["moves"]
        if "final" in g:
            expected = "".join(keys[mapping.index(c)] for c in target)
            if (
                len(moves) != 2
                or not isinstance(g["final"], str)
                or (not g["done"] and g["final"])
                or (g["done"] and g["final"] == expected) != g["correct"]
            ):
                raise ValueError("Final game action disagrees with history")
        if (
            g["uid"] != str(i)
            or len(set(moves)) != len(moves)
            or len(moves) > 2
            or set(moves) - set(keys)
            or (g["correct"] and (not g["done"] or len(moves) != 2))
            or g["history"]
            != "".join(f"Test {x} lit lamp {mapping[keys.index(x)]}.\n" for x in moves)
        ):
            raise ValueError("Invalid game")
    if len(tokens) != len(qs) + sum(1 + len(g["moves"]) for g in data["games"]):
        raise ValueError("Lost calls")
    expected = {"model", "KV", "compute"}
    if "adapter" in plan:
        expected.add("adapter")
        if not 0 < data["buffers"].get("adapter", 0) < 100:
            raise ValueError("Missing adapter costs")
    if plan["role"] != "teacher" and set(data["buffers"]) != expected:
        raise ValueError("No memory measurements")
    return hits, pairs, groups


def run(role, mode):
    file = path(role, mode)
    plan = spec(role, mode)
    run_plan(file, plan)


def verify_panel_inputs(plan, panel_inputs):
    qs, games, prompts = panel_inputs
    requests = pr.prompts(qs, games)
    if (
        plan["cases"] != digest(qs)
        or plan["layouts"] != digest((GAME, games))
        or set(prompts) != set(requests)
        or plan["inputs"] != digest((requests, [prompts[p] for p in requests]))
    ):
        raise ValueError("Unmatched panel inputs")


def run_plan(
    file,
    plan,
    *,
    model_path=None,
    executable=None,
    adapter=None,
    panel_inputs=None,
    profile=None,
    teacher_engine=None,
):
    role, mode = plan["role"], plan["mode"]
    override = {}
    if teacher_engine is not None:
        override["teacher_engine"] = teacher_engine
    if profile is not None:
        override["profile"] = profile
    if panel_inputs is None:
        qs, games = fresh(), layouts()
    else:
        qs, games, prompts = panel_inputs
        verify_panel_inputs(plan, panel_inputs)
        if role != "teacher":
            override["prompt_ids"] = prompts
            override["run_log"] = file.with_suffix(".log")
    temp = file.with_suffix(".partial")
    data = (
        read(temp)
        if temp.exists() and profile is None
        else {"plan": plan, "digest": digest(qs), "calls": [], "rows": []}
    )
    size = plan["batch"]
    old = data["rows"]
    if plan.get("work_signatures"):
        if games or role == "teacher" or mode != "reserve":
            raise ValueError("Work signatures require student questions alone")
        signatures = data.setdefault("work_signatures", [])
        if len(signatures) != len(old):
            raise ValueError("Missing work signatures")
        override["work_signatures"] = signatures
    if (
        data["plan"] != plan
        or [r["uid"] for r in old] != [q.uid for q in qs[: len(old)]]
        or (len(old) != len(qs) and len(old) % size)
    ):
        raise ValueError("Mismatched partial study")
    if model_path is not None or executable is not None or adapter is not None:
        override.update(
            {
                "run_log": file.with_suffix(".log"),
                "model_path": model_path,
                "executable": executable,
            }
        )
        if adapter is not None:
            override["adapter"] = adapter
    with runner(plan, **override) as batch:
        engine = Timed(batch, size, data["calls"])
        for i in range(len(old), len(qs), size):
            current = qs[i : i + size]
            results = engine.generate([(DIRECT, q.prompt) for q in current], BUDGET)
            for q, (pred, n, done) in zip(current, results, strict=True):
                pred = pred.strip() if done else ""
                data["rows"].append(
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "done": done,
                        "length": n,
                        "pred": pred,
                        "correct": done and pred.casefold() == q.answer.casefold(),
                    }
                )
            write(temp, data)
            print(role, mode, len(old), flush=True)
        data["games"] = play(engine, games, budget=BUDGET, record_final=True)
    data["buffers"] = {}
    if "native_checkpoint" in plan:
        import torch

        data["buffers"] = {"peak_mib": torch.cuda.max_memory_allocated() / 2**20}
    if role != "teacher":
        log = file.with_suffix(".log").read_text(errors="replace")
        if adapter is None:
            data["buffers"] = buffers(log)
        else:
            from compact_lora_trial import budgets

            data["buffers"] = budgets(log, role, adapter=True)
    data["checksum"] = digest(data)
    hits, pairs, _ = check_panel(data, plan, qs, games)
    write(file, data)
    print(
        role,
        mode,
        sum(hits.values()),
        sum(pairs.values()),
        sum(g["correct"] for g in data["games"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "live-inputs",
        INPUTS,
        ("./torch-run", "live_reserve.py", "inputs"),
        (pr.TOKENS,),
    )
    yield from trials(
        [
            ("core", "ordinary"),
            ("core", "reserve"),
            ("teacher", "ordinary"),
            ("small", "ordinary"),
            ("small", "reserve"),
        ]
    )


def precision_jobs():
    yield from trials((role, mode) for role in PRECISION for mode in MODES)


def trials(policies):
    from campaign import Work

    for role, mode in policies:
        leader = role == "teacher"
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if leader
            else ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        )
        requires = [INPUTS]
        if role in COMMANDS:
            requires.append(
                gains.cmd.marker(
                    cut.SOURCE,
                    gains.cmd.BARE if role == "cmd-tight" else gains.cmd.TOKEN,
                )
            )
        elif role in next_lookup.FILES:
            requires.append(next_lookup.completed(role))
        elif role in ranked.FILES:
            requires.append(ranked.DONE)
        elif role in slim.FILES:
            requires.append(slim.completed(role))
        elif role in FOCUS:
            import card_practice

            requires.append(card_practice.DONE)
        elif role in gains.FILES:
            arm = next(k for k, files in gains.GROUPS.items() if role in files)
            requires.append(gains.marker(arm))
        elif not leader:
            requires.append(
                LAB / STUDENTS[role] / "portable" / (portable_format(role) + ".json")
            )
        if role in PRECISION:
            import bit_deploy

            requires.append(bit_deploy.tool.done(bit_deploy.key(role)))
            requires.append(path("teacher", "ordinary"))
        if role in LOGIC:
            import logic_deploy

            source, arm = LOGIC[role]
            baseline = "core" if source == "parent" else "small"
            requires.extend(
                [
                    path(baseline, "reserve"),
                    path("teacher", "ordinary"),
                    logic_deploy.path(source, arm, "reserve"),
                    logic_deploy.tools.done(logic_deploy.key(source, arm)),
                ]
            )
        elif role in ADAPTED:
            import held_rules as rules

            if role in next_lookup.FILES:
                ref = next_lookup.SOURCE
            elif role in ranked.FILES:
                ref = slim.SOURCE
            elif role in slim.FILES:
                ref = slim.REPAIR.get(role, slim.SOURCE)
            elif role in FOCUS:
                ref = card_focus.SOURCE
            elif role in COMMANDS:
                ref = cut.SOURCE
            else:
                ref = gains.PARENTS.get(role, gains.SOURCE)
            requires.extend(
                [
                    rules.marker(role, "direct"),
                    path(ref, "reserve"),
                    path("teacher", "ordinary"),
                ]
            )
        elif role in cut.ALL:
            import held_rules as rules

            requires.extend(
                [
                    cut.marker(role),
                    rules.marker(role, "direct"),
                    path(cut.SOURCE, "reserve"),
                ]
            )
        elif role in routing.KEYS or role in layout.KEYS:
            import matched_positions

            requires.extend(
                [
                    layout.marker(role) if role in layout.KEYS else routing.DONE,
                    path("distilled-energy", "reserve"),
                    matched_positions.marker(role),
                ]
            )
        elif role in codes.KEYS:
            requires.extend(
                [
                    codes.DONE,
                    path("distilled-energy", "reserve"),
                    selective.trace.tool.done(role),
                ]
            )
        elif role in trained.KEYS:
            requires.extend(
                [
                    trained.DONE,
                    path(trained.PARENT, "reserve"),
                    selective.trace.tool.done(role),
                ]
            )
        elif role in selective.ROLES:
            source, _ = selective.ROLES[role]
            requires.extend(
                [
                    path(selective.BASELINES[source], "reserve"),
                    path("teacher", "ordinary"),
                    selective.trace.tool.done(role),
                    selective.edit.marker(source),
                ]
            )
        elif role in NARROW:
            import trace_deploy as trace

            requires.extend(
                [
                    path("core", "reserve"),
                    path("teacher", "ordinary"),
                    trace.tool.done(trace.tag(NARROW[role])),
                    contrast.MARKER,
                ]
            )
        elif role in REPAIR:
            import residual_deploy as correction

            requires.extend(
                [
                    path("core", "reserve"),
                    path("teacher", "ordinary"),
                    correction.trace.tool.done(role),
                    ffn_residual.DONE,
                ]
            )
        elif role in PREFIX:
            import prefix_deploy as d

            requires.extend(
                [
                    path("small", "reserve"),
                    path("teacher", "ordinary"),
                    d.trace.tool.done(d.key(PREFIX[role])),
                ]
            )
        elif mode == "reserve":
            requires.append(path(role, "ordinary"))
        yield Work(
            "live-" + role + "-" + mode,
            path(role, mode),
            (*cmd, "live_reserve.py", role, mode),
            tuple(requires),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "role",
        choices=(
            "inputs",
            *LABELS,
            *LOGIC,
            *PREFIX,
            *REPAIR,
            *NARROW,
            *selective.ROLES,
            *trained.KEYS,
            *codes.KEYS,
            *routing.KEYS,
            *layout.KEYS,
            *cut.ALL,
            *ADAPTED,
        ),
    )
    p.add_argument("mode", choices=MODES, nargs="?")
    a = p.parse_args()
    if a.role == "inputs":
        make_inputs()
    else:
        run(a.role, a.mode)
