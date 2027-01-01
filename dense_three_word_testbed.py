"""An independent four-family replication with new names, wording and premise values."""

import re
import sys
from functools import cache
from pathlib import Path

import dense_three_donor_testbed as prior
import dense_three_word_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
SEED = 64137493
READY = fit.ROOT / "questions.json"
REF = fit.ROOT / "teacher.json"
data = prior.data
EDITS = {
    "parcel": (
        ("The mass of package", "The measured mass of crate"),
        ("Package ", "Crate "),
        ("has a mass of", "has a measured mass of"),
        ("Is the mass of", "Is the measured mass of"),
    ),
    "inventory": (
        ("Bin ", "Tray "),
        ("bin ", "tray "),
        ("items", "units"),
        ("were taken out.", "were removed from it."),
    ),
    "order": (
        ("All finish times were distinct.", "Each runner had a different finish time."),
        ("reached the finish before", "placed ahead of"),
        ("at the finish", "in the race"),
    ),
    "route": (
        (
            "The entire list of directed train services is",
            "These are all the one-way bus connections",
        ),
        ("With changes of train allowed", "If you may change buses"),
    ),
}


@cache
def questions():
    raw = data.panel.generate(SEED)[data.panel.s.TEST]
    out = []
    for q in raw:
        text, n = data.ENTITY.subn(lambda m: m[1] + "7" + m[2], q.prompt)
        if (
            not n
            or data.ENTITY.search(text)
            or not re.search(r"\b[A-Z]7[0-9]{2}\b", text)
        ):
            raise ValueError("Missing identifiers")
        if q.group.split("-")[1] == "words":
            for a, b in EDITS[q.kind]:
                if a not in text:
                    raise ValueError("Unexpected paraphrase")
                text = text.replace(a, b)
        out.append(q._replace(prompt=text))
    data.logic.profile.indices(out)
    if len({q.prompt for q in out}) != data.panel.N:
        raise ValueError("Repeated questions")
    return out


@cache
def panel():
    z = isolated(prior)
    z.SEED, z.READY, z.REF, z.questions = SEED, READY, REF, questions
    original = z.config
    z.config = lambda: {
        **original(),
        "new_draw": checksum(SCRIPT),
        "selector": read(fit.READY)["digest"],
        "previous_draw": read(prior.READY)["digest"],
        "prompts": digest(questions()),
    }
    check = z.checked

    @cache
    def checked(file=READY):
        ids = check(file)
        held = set(map(tuple, ids))
        for seq in (prior.checked(), fit.writer.data.inputs().checked()):
            if held.intersection(map(tuple, seq)):
                raise ValueError("Previously seen input")
        return ids

    z.checked = checked
    return z


def job():
    from campaign import Work

    return Work(
        "premise-rule-panel",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--premise-rule-panel",
        ),
        (fit.READY, prior.READY, fit.writer.data.READY),
    )


def reference_job():
    from campaign import Work

    return Work(
        "premise-rule-reference",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, prior.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            panel().reference().run()
        else:
            panel().prepare()
