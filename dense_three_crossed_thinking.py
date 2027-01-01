"""Give the same 120B model more time on the relevance questions, with all student replies frozen."""

from functools import cache
from pathlib import Path

import dense_three_budget_teacher as budget
import dense_three_local_trial as local
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
trial = local.crossed
data = trial.cases
ROOT = data.ROOT / "deliberate"
EXAM = budget.EXAM
DEST = ROOT / (EXAM + ".json")


def frozen():
    return [
        *(trial.marker(a) for a in trial.ORDER),
        *(local.marker(local.CROSS, a) for a in local.fit.ORDER),
    ]


def requests(qs, direct):
    if (
        data.s.SYSTEM != budget.clock.g.live.DIRECT
        or len(qs) != data.N
        or len(direct) != data.N
    ):
        raise ValueError("Different comparison conditions")
    out = [budget.Request(digest((data.s.SYSTEM, q.prompt)), q.prompt) for q in qs]
    ids = [v.uid for v in out]
    if len(set(ids)) != len(ids) or ids != [row[0] for row in direct]:
        raise ValueError("Unmatched or repeated teacher prompt")
    return out


@cache
def stage():
    z = isolated(budget)
    z.ROOT, z.N, z.SCRIPT, z.stock = ROOT, data.N, SCRIPT, data

    @cache
    def prompts(panel):
        if panel != EXAM:
            raise ValueError("No teacher calibration in this study")
        return requests(data.questions(), data.reference().checked()["rows"])

    z.prompts = prompts
    configure = z.config

    @cache
    def cfg(panel):
        direct = read(data.DEST)
        c = direct["config"]
        spec = configure(panel)
        if (
            panel != EXAM
            or c["teacher"] != spec["teacher"]
            or c["thinking"]
            or not spec["thinking"]
            or spec["limit"] != 768
            or c["limit"] != 24
            or c["limit"] != spec["reserve"]
            or c["batch"] != spec["batch"]
            or c["count"] != data.N
            or data.N % spec["batch"]
        ):
            raise ValueError("Mismatched budget or model")
        return {
            **spec,
            "budget_driver": checksum(budget.SCRIPT),
            "direct": direct["digest"],
            "frozen": [read(p)["digest"] for p in frozen()],
        }

    z.config = cfg
    return z


def job():
    from campaign import Work

    return Work(
        "crossed-deliberation",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, data.DEST, *frozen()),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(EXAM)
