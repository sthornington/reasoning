"""Frozen sixth-panel replication of protected discrete edits and the answer boundary."""

import sys
from functools import lru_cache

import rule_fifth as prior
import rule_shield as study
import rule_time_exchange as exchange
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = study.r
ROOT = study.ROOT / "sixth"
INPUTS = ROOT / "inputs.json"
SEED = 324916
CASES = "fed8712ee9c6c835de5ca58d049822440e74d70ab8941297eb4c70777125b23d"
TOKENS = "86cdb41ad2558ea80dab7507d603cf73bb5c8ad6ff16e89fd12830af898b8de5"
STATIC = {
    "project": study.f.PARENT,
    "matched": study.f.path("matched"),
    **{k: study.path(k) for k in study.METHODS},
}
SWAP = {"first-matched": "matched", "first-protected": "protected"}


@lru_cache(maxsize=1)
def questions():
    before = tuple(q for m in (*prior.t.PANELS.values(), prior) for q in m.questions())
    qs = prior.w.build(seed=SEED, exclude=before, prefix="sixth")
    if digest(qs) != CASES or len(qs) != 144:
        raise ValueError("Different sixth panel")
    return qs


def requests():
    return prior.w.r.live.pr.prompts(questions(), [])


def verified(ids):
    req = requests()
    if digest((req, ids)) != TOKENS:
        raise ValueError("Different tokenization")
    return {
        b: dict(zip(req, ids[tag], strict=True))
        for b, tag in ((24, "direct"), (768, "deliberating"))
    }


def marker(k, budget=768):
    if not (
        (k == "teacher" and budget in (24, 768))
        or (k in (*STATIC, *SWAP) and budget == 768)
    ):
        raise ValueError("Unknown sixth-panel trial")
    return ROOT / str(budget) / (k + ".json")


def prepare():
    from campaign import Work

    return Work(
        "rule-sixth-inputs",
        INPUTS,
        ("./torch-run", "rule_sixth.py", "inputs"),
        (study.DONE,),
    )


def job(k):
    from campaign import Work

    out = marker(k)
    deps = [INPUTS, study.DONE]
    if k == "teacher":
        command = prior.job("teacher", 768).command[:-3]
    else:
        command = exchange.job("project").command[:-2]
        if k != "project":
            deps.append(marker("project"))
        if k in SWAP:
            deps.append(marker(SWAP[k]))
    return Work("rule-sixth-" + k, out, (*command, "rule_sixth.py", k), tuple(deps))


def config(k, data):
    marker(k)
    frozen = read(study.DONE)["config"]
    files = {"project": frozen["parent"], "matched": frozen["old"], **data["files"]}
    if k not in (*STATIC, *SWAP) or set(files) != set(STATIC):
        raise ValueError("Unexpected student")
    samples = prior.ordered_examples(verified(read(INPUTS)), questions(), 768)
    return {
        "version": 1,
        "model": files["project" if k in SWAP else k],
        "alternate": files[SWAP[k]] if k in SWAP else None,
        "method": k,
        "budget": 768,
        "prompts": digest(samples),
        "rows": frozen["rows"],
        "runner": digest(exchange.sources() if k in SWAP else r.test.sources()),
    }, samples


def validate(k, data, reference):
    r.test.d.validate(data)
    if k in SWAP:
        if reference is None:
            raise ValueError("Missing independent native run")
        exchange.validate(data, reference)


def checked(k, budget=768, study_data=None):
    if k == "teacher":
        return prior.s.checked(k, budget, sys.modules[__name__])[0]
    doc = read(marker(k, budget))
    data = study.checked() if study_data is None else study_data
    cfg, _ = config(k, data)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Sixth panel changed")
    base = checked("project", study_data=data) if k in SWAP else None
    validate(k, doc["data"], base)
    return doc["data"]


def run(k):
    if k == "inputs":
        if not study.DONE.exists():
            raise ValueError("Unfrozen deployments")
        ids = prior.s.tokenize(requests())
        prior.ordered_examples(verified(ids), questions(), 768)
        write(INPUTS, ids)
        return
    if k == "teacher":
        prior.s.run(k, 768, sys.modules[__name__])
        return
    with r.trial.mix.source_snapshot():
        data = study.checked()
        cfg, examples = config(k, data)
        out = marker(k)
        out.parent.mkdir(parents=True, exist_ok=True)
        base = None
        extra = ()
        if k in SWAP:
            base = checked("project", study_data=data)
            extra = (STATIC[SWAP[k]],)
            if checksum(extra[0]) != cfg["alternate"]:
                raise ValueError("Unknown borrowed rows")
        exe = exchange.build() if extra else r.test.build(False)
        doc = r.test.d.execute(
            cfg,
            examples,
            out.with_suffix(".log"),
            path=STATIC["project" if extra else k],
            runner=exe,
            extra_paths=extra,
        )
        validate(k, doc, base)
        if (extra and checksum(extra[0]) != cfg["alternate"]) or config(k, data)[
            0
        ] != cfg:
            raise ValueError("Changed study")
    write(out, {"config": cfg, "data": doc, "digest": digest(doc)})
    print(
        "Verified",
        k,
        len(study.f.report.PAIRS(doc["modes"]["10" if extra else "00"]["scores"])),
    )


if __name__ == "__main__":
    run(sys.argv[1])
