"""Score short-budget reasoning and autonomous play on the existing 112-pair panel."""

import argparse

import card_focus as f
import live_reserve as live
import second_width
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = f.ROOT / "unaided"
MODE = "direct"
BUDGET = f.e.pr.MODES[MODE]
FILES = {
    "teacher": "120B teacher",
    f.e.TRAINED: "Trained Q4 before reordering",
    "distilled-plain": "Uncut Q3 original order",
    f.h.LEAD: "Uncut Q3 nineteen",
    "distilled-energy": "Uncut Q3 all sorted",
    "cut-before": "Original order, unrefitted",
    "cut-joint": "Nineteen sorted, unrefitted",
    "cut-after": "All sorted, unrefitted",
    f.SOURCE: "Original order, refitted",
    f.n.TEACHER: "Nineteen refitted",
    "gain-after": "All sorted, refitted",
    **f.TRAINED,
    **second_width.FILES,
    **live.ranked.FILES,
    **live.next_lookup.FILES,
}
PARENTS = {
    "distilled-plain": f.e.TRAINED,
    f.h.LEAD: f.e.TRAINED,
    "distilled-energy": f.e.TRAINED,
    "cut-before": "distilled-plain",
    "cut-joint": f.h.LEAD,
    "cut-after": "distilled-energy",
    **f.n.PARENTS,
    f.n.TEACHER: "cut-joint",
    **dict.fromkeys(second_width.RAW, f.SOURCE),
    **second_width.REPAIR,
    **dict.fromkeys(live.ranked.FILES, f.SOURCE),
    **dict.fromkeys(live.next_lookup.FILES, live.next_lookup.SOURCE),
}


def marker(k):
    return ROOT / k / "complete.json"


def spec(k):
    return {
        "mode": MODE,
        "budget": BUDGET,
        "model": f.e.rev.fingerprint(k),
        "panel": digest((live.fresh(), live.DIRECT, live.GAME, live.layouts())),
        "version": 1,
    }


class Recorded:
    def __init__(self, engine, limit=BUDGET):
        self.engine = engine
        self.limit = limit
        self.moves = []

    def generate(self, requests, budget):
        if budget != self.limit:
            raise ValueError("Budget changed")
        if self.engine is not None:
            # Native and server engines return tuples and lists respectively.
            # Keep the recorded representation stable across a JSON round trip.
            output = [list(x) for x in self.engine.generate(requests, budget)]
            self.moves.append([digest(requests), output])
        else:
            query, output = self.moves.pop(0)
            if query != digest(requests):
                raise ValueError("Game actions changed")
        if len(output) != len(requests) or any(
            not 0 <= n <= budget for text, n, done in output
        ):
            raise ValueError("Invalid game action")
        return output


async def evaluate(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Wrong test")
    qs = live.fresh()
    texts = engine.generate([(live.DIRECT, q.prompt) for q in qs], BUDGET)
    rows = []
    for q, (text, n, done) in zip(qs, texts, strict=True):
        pred = text.strip() if done else ""
        rows.append(
            {
                "uid": q.uid,
                "domain": q.domain,
                "length": n,
                "done": done,
                "pred": pred,
                "correct": done and pred.casefold() == q.answer.casefold(),
            }
        )
    wrapper = Recorded(engine)
    games = live.play(wrapper, live.layouts(), budget=BUDGET)
    return {"rows": rows, "games": games, "moves": wrapper.moves, "digest": digest(qs)}


def score(result):
    qs = live.fresh()
    hits = live.scores(result, qs)
    pairs, groups = live.paired_questions(qs, hits)
    for q, rec in zip(qs, result["rows"], strict=True):
        if (
            q.uid != rec["uid"]
            or not 0 <= rec["length"] <= BUDGET
            or (not rec["done"] and rec["pred"])
        ):
            raise ValueError("Answer mismatch")
    replay = Recorded(None)
    replay.moves = list(result["moves"])
    if (
        result["games"] != live.play(replay, live.layouts(), budget=BUDGET)
        or replay.moves
    ):
        raise ValueError("Invalid game history")
    return metrics(result, pairs, groups)


def metrics(data, pairs, groups):
    solves = {k for k, done in pairs.items() if done}
    return {
        "pairs": solves,
        "games": {g["uid"] for g in data["games"] if g["correct"]},
        "groups": {name: set(v) & solves for name, v in groups.items()},
        "cut": sum(not r["done"] for r in data["rows"]),
    }


def checked(k):
    data = read(marker(k))
    if data["spec"] != spec(k) or data["digest"] != digest(data["result"]):
        raise ValueError("Changed reasoning run")
    return score(data["result"])


def save(k, result, resources):
    stats = score(result)
    print("Complete pairs, wins", len(stats["pairs"]), len(stats["games"]), flush=True)
    write(
        marker(k),
        {
            "spec": spec(k),
            "result": result,
            "digest": digest(result),
            "resources": resources,
        },
    )
    checked(k)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Teacher only")
    if not marker(k).exists():
        save(k, await evaluate(engine, MODE), {})
    checked(k)


def jobs():
    from campaign import Work

    for key in FILES:
        cmd = (".local/research-tools/bin/python", "-u")
        if key != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        yield Work(
            "quick-logic-" + key,
            marker(key),
            (*cmd, "quick_reasoning.py", key),
            (live.path("teacher", "ordinary"), f.n.cmd.rules.marker(key, "direct")),
        )


def long_teacher():
    d = read(live.path("teacher", "ordinary"))
    _, pairs, groups = live.check(d, live.spec("teacher", "ordinary"))
    return metrics(d, pairs, groups)


def paired_limits(short, teacher):
    """Keep the two policies separate and track losses along the actual lineage."""
    from followups import row
    from logic_report import live_scores

    long = {"teacher": teacher}
    table = []
    for k, label in FILES.items():
        if k != "teacher" and live.path(k, "reserve").is_file():
            data, _ = live_scores(k, "reserve")
            long[k] = {
                "pairs": set.union(*(v for key, v in data.items() if key != "game")),
                "games": data["game"],
            }
        if k not in short and k not in long:
            continue
        parent = PARENTS.get(k, f.SOURCE if k in f.TRAINED else None)
        for name in ("pairs", "games"):

            def total(values, k=k, name=name):
                return len(values[k][name]) if k in values else "–"

            losses = []
            for values in (short, long):
                if parent in values and k in values:
                    before, after = values[parent][name], values[k][name]
                    losses.extend((len(before - after), len(after - before)))
                else:
                    losses.extend(("–", "–"))
            table.append(
                row(
                    label,
                    name,
                    FILES.get(parent, "–"),
                    total(short),
                    *losses[:2],
                    total(long),
                    *losses[2:],
                    len(teacher[name] - long[k][name]) if k in long else "–",
                )
            )
    return [
        "### Which reasoning losses persist with more time?",
        "",
        "For each policy, count paired successes out of 112 and wins out of 24. Lost and Added compare the exact same problems against the named preceding file under that policy. The last column counts longer teacher successes missed by each longer student run. Dashes leave unavailable comparisons open. At 768 tokens students reserve space for the final answer. The 120B teacher uses its native reasoning policy. Changing policy also changes how the models use their budget.",
        "",
        "| File | Test | Preceding file | At 24 | Lost | Added | At 768 | Lost | Added | Teacher wins lost at 768 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


def report():
    from followups import row
    from reasoning_guard_report import TITLES
    from trained_report import overlap

    results = {k: checked(k) for k in FILES if marker(k).exists()}
    if not results:
        return []
    ref = long_teacher()
    names = list(ref["groups"])
    details = []
    compared = []
    for k, stats in {"long": ref, **results}.items():
        label = "120B teacher, 768" if k == "long" else FILES[k]
        details.append(
            row(
                label,
                *(len(stats["groups"][name]) for name in names),
                len(stats["pairs"]),
                len(stats["games"]),
                stats["cut"],
            )
        )
        if k not in ("long", "teacher"):
            for key in ["pairs", "games"]:
                for model in dict.fromkeys(
                    ("long", "teacher", f.SOURCE, PARENTS.get(k))
                ):
                    if model != k and (model == "long" or model in results):
                        before = ref if model == "long" else results[model]
                        compared.append(
                            row(
                                label,
                                key,
                                "120B teacher, 768"
                                if model == "long"
                                else FILES[model],
                                *overlap(before[key], stats[key]),
                            )
                        )
    return [
        "## Did the card edits preserve unaided reasoning and play?",
        "",
        "Use the [same private problems](ACTIVATIONS.md#what-happens-away-from-the-catalog) as the 768-token live test. Each short reply has 24 tokens. The first row shows the longer teacher policy as a separate reference. Each skill counts sixteen pairs where both answers must be right after changing one premise. Cut counts unfinished replies on the 224 individual questions. Each game requires two distinct tests and a correct final action. No research tools are available on this panel.",
        "",
        row("File", *(TITLES[name] for name in names), "Pairs /112", "Wins /24", "Cut"),
        row("---", *(["---:"] * (len(names) + 3))),
        *details,
        "",
        "Each comparison counts exact successes kept, lost and added against the named reference. The tests are shared across models and have already been used in development.",
        "",
        "| File | Test | Reference | Kept | Lost | Added |",
        "|---|---|---|---:|---:|---:|",
        *compared,
        "",
        *paired_limits(results, ref),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    key = parser.parse_args().key
    if key == "teacher":
        from tool_names import run_session

        run_session(
            key,
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(
            key,
            *f.e.run_student(key, MODE, marker(key).parent, evaluate_panel=evaluate),
        )
