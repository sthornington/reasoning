"""Paired transfer of native feed-forward corrections to unseen draws with a live teacher."""

import secrets
import sys
from functools import lru_cache

import dense_retention as retention
import dense_trial as t
import work_repeat as repeat
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, live = t.d, t.L
ROOT = d.ROOT / "holdout"
SEAL = ROOT / "seal.json"
INPUTS = ROOT / "inputs.json"
TEACHER = "teacher"
RESET = "uniform-repeat"
ORDER = (TEACHER, d.ORIGINAL, d.PACKED, d.ARMS[0], d.ARMS[1], RESET)
BUTTONS = (("BKS", "DFQ"), ("HYU", "WMR"))
UNAIDED = tuple(k for k in repeat.DOMAINS if k != "evidence")


@lru_cache(maxsize=1)
def excluded():
    prompts = {q.prompt for q in (*live.fresh(), *live.questions(), *repeat.panel()[0])}
    for histories, tools in d.examples():
        prompts.update(x[0] for x in histories)
        prompts.update(x["user"] for x in tools)
    return frozenset(prompts)


@lru_cache(maxsize=4)
def panel(seeds):
    if len(seeds) != 2 or abs(seeds[0] - seeds[1]) < 4:
        raise ValueError("Expected two independent draws")
    tasks, games = [], []
    for j, (seed, labels) in enumerate(zip(seeds, BUTTONS, strict=True)):
        cases, play = repeat.build_panel(seed, labels, f"draw{j}")
        tasks.extend(cases)
        games.extend(play)
    if (
        len(tasks) != 224
        or len({q.prompt for q in tasks} - excluded()) != 224
        or len({q.uid for q in tasks}) != 224
        or len(games) != 24
        or len({(k, m) for k, m, _ in games}) != 24
    ):
        raise ValueError("Overlapping questions or games")
    for a, b in zip(tasks[::2], tasks[1::2], strict=True):
        if (
            a.domain != b.domain
            or a.uid.rsplit("-", 1)[0] != b.uid.rsplit("-", 1)[0]
            or a.answer == b.answer
        ):
            raise ValueError("Unmatched pair")
    for j in range(2):
        for kind in repeat.DOMAINS:
            if sum(q.domain == kind for q in tasks[112 * j : 112 * (j + 1)]) != 16:
                raise ValueError("Unbalanced draw")
    return tasks, games


def model(k):
    if k not in ORDER:
        raise ValueError("Unregistered model")
    return d.PACKED if k == RESET else k


def marker(k):
    model(k)
    return ROOT / (k + ".json")


def registration(seeds):
    tasks, games = panel(seeds)
    weights = {k: t.info(model(k))["model"] for k in ORDER if k != TEACHER}
    weights[TEACHER] = live.spec("teacher", "ordinary")["model"]
    return {
        "version": 1,
        "seeds": list(seeds),
        "order": list(ORDER),
        "weights": weights,
        "cases": digest(tasks),
        "games": digest((live.GAME, games)),
        "budget": live.BUDGET,
    }


def seal():
    doc = read(SEAL)
    if doc["registration"] != registration(tuple(doc["registration"]["seeds"])) or doc[
        "digest"
    ] != digest(doc["registration"]):
        raise ValueError("Changed comparison")
    return doc


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not SEAL.exists():
        for _ in range(32):
            seeds = (secrets.randbits(32), secrets.randbits(32))
            try:
                panel(seeds)
            except ValueError:
                continue
            reg = registration(seeds)
            tmp = SEAL.with_suffix(".pending")
            write(tmp, {"registration": reg, "digest": digest(reg)})
            tmp.replace(SEAL)
            break
        else:
            raise ValueError("Could not obtain two disjoint panels")
    spec = seal()
    if not INPUTS.exists():
        tasks = panel(tuple(spec["registration"]["seeds"]))
        encoded = repeat.tokenize(tasks)
        tmp = INPUTS.with_suffix(".pending")
        write(tmp, {"seal": spec["digest"], **encoded})
        dataset(tmp)
        tmp.replace(INPUTS)
    dataset()
    print("Verified two new draws of 56 pairs and 12 games each", flush=True)


def dataset(path=INPUTS):
    spec = seal()
    data = read(path)
    tasks, games = panel(tuple(spec["registration"]["seeds"]))
    prompts = live.pr.prompts(tasks, games)
    if data["seal"] != spec["digest"] or data["digest"] != digest(
        (prompts, data["ids"])
    ):
        raise ValueError("Different tokenization or panel")
    mapping = dict(zip(prompts, data["ids"], strict=True))
    return (tasks, games, mapping), spec, data["digest"]


def config(k, data):
    (_, spec, ids) = data
    reg = spec["registration"]
    if k == TEACHER:
        cfg = live.spec("teacher", "ordinary")
    else:
        cfg = t.config(model(k), "reserve")
        # The other panel's teacher results play no role in this fresh draw.
        cfg.pop("teacher")
        cfg["role"] = "holdout-" + k
    if cfg["model"] != reg["weights"][k] or cfg["budget"] != reg["budget"]:
        raise ValueError("Different weights or allowance")
    return {
        **cfg,
        "cases": reg["cases"],
        "layouts": reg["games"],
        "inputs": ids,
        "registration": spec["digest"],
    }


def checked(k, data=None, path=None):
    data = dataset() if data is None else data
    cfg = config(k, data)
    doc = read(path or marker(k))
    qs, games, _ = data[0]
    live.verify_panel_inputs(cfg, data[0])
    _, hits, groups = live.check_panel(doc, cfg, qs, games)
    if k == RESET:
        checked(d.PACKED, data)
        if t.replay(doc, "reserve") != t.replay(read(marker(d.PACKED)), "reserve"):
            raise ValueError("Independent reasoning replay differed")
    if set(groups) != set(repeat.DOMAINS) or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Missing comparisons")
    scores = {kind: {p for p in g if hits[p]} for kind, g in groups.items()}
    scores["unaided"] = set.union(*(scores[kind] for kind in UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k):
    data = dataset()
    cfg = config(k, data)
    kwargs = {}
    if k != TEACHER:
        path = t.model(model(k))
        kwargs.update(model_path=path, executable=t.search.c.m.runtime.SERVER)
        if checksum(path) != cfg["model"]:
            raise ValueError("Different student")
    tmp = marker(k).with_suffix(".pending.json")
    live.run_plan(tmp, cfg, panel_inputs=data[0], **kwargs)
    if (k != TEACHER and checksum(path) != cfg["model"]) or cfg != config(k, dataset()):
        raise ValueError("Deployment changed during comparison")
    scores = checked(k, data, tmp)
    tmp.replace(marker(k))
    print("Verified", k, {key: len(v) for key, v in scores.items()}, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "dense-draws-inputs",
        INPUTS,
        ("./torch-run", "dense_holdout.py", "prepare"),
        (t.edits.DONE, t.marker(d.ARMS[0], "reserve"), live.INPUTS),
    )
    for j, k in enumerate(ORDER):
        command = (
            ("./vllm-run", "memory_watch.py") if k == TEACHER else d.job().command[:-2]
        )
        parents = [INPUTS, SEAL]
        if j:
            parents.append(marker(ORDER[j - 1]))
        yield Work(
            "dense-draws-" + k,
            marker(k),
            (*command, "dense_holdout.py", k),
            tuple(parents),
        )


def report():
    if not INPUTS.is_file():
        return []
    data = dataset()
    lines = [
        "### Does feed-forward correction recover reasoning on two new draws?",
        "",
        "The [registered comparison](ACTIVATIONS.md#does-the-reasoning-gain-repeat-on-new-questions) uses 224 new questions and 24 games. Both answers in a pair must be correct. Unaided excludes evidence. A game requires two legal tests and a strictly correct final answer. Each model gets 768 tokens per reply. The 120B teacher ends its own deliberation. Students reserve room for a final answer and use no adapter.",
        "",
    ]
    if not marker(TEACHER).is_file():
        return lines + [
            "The draws and weight identities are frozen. No teacher score is available yet.",
            "",
        ]
    table = []
    comparisons = []
    results = {}
    for k in ORDER:
        if not marker(k).is_file():
            break
        score = results[k] = checked(k, data)
        doc = read(marker(k))
        table.append(
            row(
                k,
                *(len(score[f]) for f in ("unaided", *UNAIDED, "evidence", "games")),
                f"{sum(t for t, _ in doc['calls']):.1f}",
                "—" if k == TEACHER else f"{sum(doc['buffers'].values()):,.2f}",
            )
        )
        parent = results.get(d.ORIGINAL, score)
        ref = results.get(d.PACKED, parent)
        for kind in ("unaided", *UNAIDED, "evidence", "games"):
            cur = score[kind]
            gold = results[TEACHER][kind]
            uniform = ref[kind]
            prior = parent[kind]
            split = sum(
                (int(key) < 12 if kind == "games" else key.startswith("draw0-"))
                for key in cur
            )
            comparisons.append(
                row(
                    k,
                    kind,
                    split,
                    len(cur) - split,
                    len(gold - cur) if k != TEACHER else "—",
                    len((prior & gold) - cur) if k != TEACHER else "—",
                    len(cur - uniform) if k != TEACHER and d.PACKED in results else "—",
                    len(uniform - cur) if k != TEACHER and d.PACKED in results else "—",
                    len((prior - uniform) & cur)
                    if k != TEACHER and d.PACKED in results
                    else "—",
                )
            )
    lines.extend(
        [
            "| Model | Unaided /96 | Arithmetic | Order | Grid | Logic | Riddle | Rule | Evidence /16 | Games /24 | Seconds | Buffers MiB |",
            "|---|" + "---:|" * 11,
            *table,
            "",
            "Elapsed time covers batched generation. Buffers are the student's reported server allocations. Draws A and B each have half the cases. Missed counts teacher successes absent from the student. Lost shared counts losses among the original parent's teacher successes. Gains and losses compare against uniform compression. Recovered counts original parent successes lost during compression and restored by the edit.",
            "",
            "| Model | Domain | A | B | Missed | Lost shared | Gained | Lost | Recovered |",
            "|---|---|" + "---:|" * 7,
            *comparisons,
            "",
        ]
    )
    lines.extend(
        retention.report(
            results,
            results[TEACHER],
            (
                (d.ORIGINAL, d.PACKED),
                (d.PACKED, d.ARMS[0]),
                (d.PACKED, d.ARMS[1]),
                (d.ARMS[1], d.ARMS[0]),
                (d.ORIGINAL, d.ARMS[0]),
            ),
            fresh=True,
        )
    )
    if RESET in results:
        lines.extend(
            [
                "Reopening the uniform file reproduced all responses, test actions, token counts and termination states exactly.",
                "",
            ]
        )
    return lines


def spacing():
    if not marker(d.ORIGINAL).is_file():
        return []
    import rule_sequence_games as game

    data = dataset()
    layouts = data[0][1]
    parent, parent_spaces = game.match(read(marker(d.ORIGINAL))["games"], layouts)
    lines = [
        "### Did the game formatting problem repeat on the fresh draws?",
        "",
        "Spaces uses the existing diagnostic that accepts spaces between three otherwise correct letters. It still requires both legal moves and a completed reply. The official measure is Strict. Both loss columns compare with the 1.86 GB parent under the indicated scoring rule.",
        "",
        "| Model | Two legal moves /24 | Strict /24 | Spaces /24 | Strict losses | Spaces losses |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ORDER:
        if not marker(k).exists():
            break
        checked(k, data)
        games = read(marker(k))["games"]
        strict, relaxed = game.match(games, layouts)
        lines.append(
            row(
                k,
                sum(len(g["moves"]) == 2 for g in games),
                len(strict),
                len(relaxed),
                len(parent - strict),
                len(parent_spaces - relaxed),
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1])
