"""Separate the effects of reading an action and writing it, including token timing."""

import math
from functools import partial
from pathlib import Path

import season_trial as t
import verb_switch as s
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = s.ROOT / "factor"
CPP = Path("verb_factor.cpp")
MODES = {
    "0": "Original",
    "3": "Input, turn",
    "4": "Output, turn",
    "1": "Both, turn",
    "6": "Input, token",
    "7": "Output, token",
    "5": "Both, token",
}
SHORT = {"6": "3", "7": "4", "5": "1"}
SIZES = {"prior": 240, "season": 288}


def program():
    source = s.CPP.read_text()
    start, end = source.index("struct Switch {"), source.index("static Tokens tokenize")
    source = source[:start] + CPP.read_text() + "\n" + source[end:]
    for before, after in (
        ('#include "timed_rows.cpp"', f'#include "{s.t.CPP.resolve()}"'),
        (
            "const std::vector<Tokens> & prompts) {",
            "const std::vector<Tokens> & prompts, Switch & rows, int mode) {",
        ),
        (
            "        llama_batch_ext_clear(b);",
            "        if(t==1 && mode>=5 && mode<=7) rows.set(0);\n        llama_batch_ext_clear(b);",
        ),
        (
            "            auto top=std::max_element",
            "            if(!t) rows.inspect(mode,prompts[live[j]],z,size);\n            auto top=std::max_element",
        ),
        (
            "rows.set(true); rows.set(false);",
            "rows.set(1); rows.set(2); rows.set(3); rows.set(0);",
        ),
        ("(mode==0 || mode==1)", "(mode>=0 && mode<=8)"),
        ("n<=256", "n<=Slots"),
        ("rows.set(mode==1);", "rows.set(Switch::bits(mode));"),
        (
            "llama_vocab_n_tokens(vocab),p);",
            "llama_vocab_n_tokens(vocab),p,rows,mode);",
        ),
        ("    rows.set(false);", "    rows.set(0); rows.finish();"),
    ):
        if source.count(before) != 1:
            raise ValueError("Switch implementation changed")
        source = source.replace(before, after)
    return source


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "factor.cpp"
    src.write_text(program())
    exe = src.with_suffix("")
    s.t.build(src, exe)
    return exe


def marker(n, panel):
    if n not in s.r.vote.slots.SIZES or panel not in SIZES:
        raise ValueError("Unknown deployment")
    return ROOT / f"{n}-{panel}.json"


def job(n, panel):
    from campaign import Work

    return Work(
        f"verb-factor-{n}-{panel}",
        marker(n, panel),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_factor.py",
            str(n),
            panel,
        ),
        (s.marker(n) if panel == "prior" else t.marker(f"{n}-matched"),),
    )


def config(n, panel):
    marker(n, panel)
    return {
        "version": 1,
        "panel": panel,
        "model": s.config(n),
        "seal": t.seal() if panel == "season" else None,
        "arms": list(MODES),
        "runner": digest(program().replace(str(s.t.CPP.resolve()), s.t.CPP.name)),
    }


class Probe(s.Process):
    def __init__(self, *args):
        self.metrics = []
        super().__init__(*args)

    def line(self):
        response = super().line()
        while response.startswith("SCORE "):
            _, a, b, c, alt = response.split()
            self.metrics.append(
                [float.fromhex(a), float.fromhex(b), float.fromhex(c), int(alt)]
            )
            response = super().line()
        return response


def winner(values):
    a, b, c, other = values
    if (
        not all(math.isfinite(v) for v in (a, b, c))
        or not 0 <= other < 131072
        or other in s.r.SELECT
    ):
        raise ValueError("Invalid action scores")
    return (
        max(zip((a, b, c), (-s.r.SELECT[0], -s.r.SELECT[1], -other), strict=True))[1]
        * -1
    )


def compare(model, panel, modes=MODES):
    panels = None
    if panel == "season":
        panels = tuple((k, partial(t.evaluate, label=k)) for k in t.LABELS)
    trials, history = {}, {}
    for arm in (*modes, "0"):
        model.metrics.clear()
        result, tokens = s.trial(model, arm + "8", panels)
        first = [ids[0] for k in t.LABELS for ids in tokens[k][0]]
        metrics = list(model.metrics)
        if len(first) != SIZES[panel] or first != list(map(winner, metrics)):
            raise ValueError("Opening logits disagree with generated answers")
        if arm in trials:
            if (
                tokens != history[arm]
                or trials[arm]["scores"] != metrics
                or any(
                    trials[arm]["doc"][k]["rows"] != result[k]["rows"] for k in result
                )
            ):
                raise ValueError("Different replay after rollback")
            continue
        trials[arm] = {"doc": result, "scores": metrics, "tokens": first}
        history[arm] = tokens
    return trials


def panels(panel):
    if panel == "prior":
        return {"first": s.c.g.t.task.panel(), "second": s.c.g.panel()}
    if panel != "season":
        raise ValueError("Unknown year")
    book = t.b.load()
    return {k: t.panel(book, k) for k in t.LABELS}


def check_scores(trials, count, modes=MODES):
    if set(trials) != set(modes):
        raise ValueError("Incomplete interventions")
    for arm, trial in trials.items():
        scores = trial["scores"]
        if len(scores) != count or list(map(winner, scores)) != trial["tokens"]:
            raise ValueError("Unmatched logits")
        if arm in SHORT and scores != trials[SHORT[arm]]["scores"]:
            raise ValueError("Future edit affected first token")
    for a, b in (("0", "4"), ("3", "1")):
        if any(
            left[2:] != right[2:]
            for left, right in zip(
                trials[a]["scores"], trials[b]["scores"], strict=True
            )
        ):
            raise ValueError("Unedited vocabulary changed")


def validate(n, panel, data):
    if panel == "prior":
        reference = s.checked(n)[1]
    else:
        reference = t.checked(f"{n}-matched")[1]
    return replay(panel, data, reference["trials"], MODES)


def replay(panel, data, reference, modes):
    trials = data["trials"]
    check_scores(trials, SIZES[panel], modes)
    if (
        not 10080 <= data["state"] <= 10600
        or not 0 < sum(data["buffers"].values()) < 1e6
        or any(
            not 0 <= p["switch"] <= p["seconds"] < 1e5
            for d in trials.values()
            for p in d["doc"].values()
        )
    ):
        raise ValueError("Inconsistent costs")
    for arm, control in (("0", "00"), ("1", "10")):
        for k in t.LABELS:
            if trials[arm]["doc"][k]["rows"] != reference[control][k]["rows"]:
                raise ValueError("Earlier deployment did not reproduce")
    if panel == "season":
        book = t.b.load()
        return {arm: t.scores(v["doc"], book) for arm, v in trials.items()}
    return {
        arm: s.c.score({**v["doc"], "buffers": data["buffers"]}, {"mode": "direct"})
        for arm, v in trials.items()
    }


def checked(n, panel):
    doc = read(marker(n, panel))
    if digest(doc["data"]) != doc["digest"] or config(n, panel) != doc["config"]:
        raise ValueError("Changed factor run")
    return validate(n, panel, doc["data"]), doc["data"]


def run(n, panel):
    cfg = config(n, panel)
    file = marker(n, panel)
    data = s.run_worker(
        cfg["model"], file, build(), Probe, lambda model: compare(model, panel)
    )
    out = validate(n, panel, data)
    if config(n, panel) != cfg:
        raise ValueError("Changed conditions")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    if checked(n, panel)[0] != out:
        raise ValueError("Failed replay")
    for arm, records in out.items():
        print(
            arm,
            {
                k: {
                    name: len(value) if isinstance(value, set) else value
                    for name, value in doc.items()
                }
                for k, doc in records.items()
            },
        )


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]), sys.argv[2])
