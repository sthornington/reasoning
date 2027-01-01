"""Independent transfer draw with longer identifiers for every student and teacher."""

from functools import cache
from pathlib import Path

import dense_three_boundary_cases as crossed
import dense_three_direct_reference as direct
import dense_three_donor_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

data = fit.teacher.data
SCRIPT = Path(__file__)
SEED = 30961497
READY = fit.ROOT / "fresh.json"
REF = fit.ROOT / "reference.json"


@cache
def questions():
    raw = data.panel.generate(SEED)[data.panel.s.TEST]
    out = []
    changes = {
        "parcel": (("package", "shipment"), ("Package", "Shipment")),
        "inventory": (("Bin ", "Box "), ("bin ", "box "), ("items", "pieces")),
        "order": (
            ("reached the finish before", "finished ahead of"),
            ("at the finish", "in the race"),
        ),
        "route": (
            ("directed train services", "one-way rail services"),
            ("With changes of train allowed", "Allowing transfers"),
        ),
    }
    for q in raw:
        text = data.ENTITY.sub(lambda m: m[1] + "1" + m[2], q.prompt)
        if q.group.split("-")[1] == "words":
            for before, after in changes[q.kind]:
                if before not in text:
                    raise ValueError("Changed template")
                text = text.replace(before, after)
        if text == q.prompt or data.ENTITY.search(text):
            raise ValueError("Expected new identifiers")
        out.append(q._replace(prompt=text))
    if len({q.prompt for q in out}) != data.panel.N:
        raise ValueError("Repeated test")
    data.logic.profile.indices(out)
    return out


def config():
    return {
        "script": checksum(SCRIPT),
        "seed": SEED,
        "questions": digest(questions()),
        "generator": checksum(data.panel.SCRIPT),
        "models": read(fit.READY)["digest"],
        "previous": read(crossed.READY)["digest"],
        "tokenizer": data.config()["tokenizer"],
    }


@cache
def checked(file=READY):
    seq = fit.t.j.c.load(file, config())
    used = set(map(tuple, seq))
    if (
        len(seq) != data.panel.N
        or len(used) != len(seq)
        or any(
            v[:2] != [1, 17] or not 4 < len(v) < 488 or min(v) < 0 or max(v) >= 131072
            for v in seq
        )
    ):
        raise ValueError("Unusable fresh prompts")
    for previous in (crossed.checked(), data.logic.inputs(), *data.checked().values()):
        if used & set(map(tuple, previous)):
            raise ValueError("Reused prompts")
    return seq


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    s = data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return s.base.transfer.encode(
            tok, {"system": data.panel.s.SYSTEM, "user": q.prompt, "gold": "unused"}
        )[0]

    if [encode(q) for q in data.questions(data.TRAIN)] != data.checked()[data.TRAIN]:
        raise ValueError("Unexpected tokenizer")
    seq = [encode(q) for q in questions()]
    fit.t.j.c.save(READY, config(), seq, checked)
    print("Verified fresh independently encoded prompts", len(seq), flush=True)


@cache
def reference():
    z = isolated(direct)
    z.DEST = REF

    @cache
    def exam():
        checked()
        return [{"system": data.panel.s.SYSTEM, "user": q.prompt} for q in questions()]

    z.exam = exam
    original = z.config
    z.config = lambda: {
        **original(),
        "source": checksum(SCRIPT),
        "testbed": read(READY)["digest"],
    }
    return z.reference()


def job():
    from campaign import Work

    return Work(
        "premise-donor-testbed",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--premise-donor-testbed",
        ),
        (fit.READY, crossed.READY),
    )


def reference_job():
    from campaign import Work

    return Work(
        "premise-donor-reference",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, direct.DEST),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            reference().run()
        else:
            prepare()
