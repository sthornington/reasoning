"""Generate complete answers at the same total width under transferred schedules."""

import argparse
import json

import stream_stop as stop
import width_transfer as w
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s = stop.s
tr = w.tr
ARMS = ("others", "reverse", "later", "earlier")


def marker(role, arm):
    if arm not in ARMS:
        raise ValueError("Unknown allocation")
    return w.marker(role).with_name("width-answers-" + arm + ".json")


def jobs(role):
    from campaign import Work

    for arm in ARMS:
        yield Work(
            f"width-answers-{role}-{arm}",
            marker(role, arm),
            ("./torch-run", "width_answers.py", role, arm),
            (
                w.marker(role),
                s.marker(role, "intact"),
                s.marker(role, "cut"),
                stop.marker(role, "intact"),
                stop.marker(role, "cut"),
            ),
        )


def config(role, arm):
    marker(role, arm)
    for base in ("intact", "cut"):
        stop.checked(role, base)
    return {
        "version": 1,
        "role": role,
        "arm": arm,
        "schedule": w.config(role)["schedules"][arm],
        "source": digest(w.checked(role)),
        "questions": digest(s.questions()),
        "inputs": s.TOKENS,
        "controls": [digest(read(stop.marker(role, k))) for k in ("intact", "cut")],
        "teacher": digest(sorted(s.teacher())),
        "suffix": stop.SUFFIX,
        "cap": stop.CAP,
        "budget": s.BUDGET,
    }


def verify(doc, cfg):
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed width generation")
    return stop.score(doc["data"]["native"], doc["data"]["endings"])


def checked(role, arm):
    return verify(read(marker(role, arm)), config(role, arm))


def run(role, arm):
    import torch

    torch.set_num_threads(2)
    cfg = config(role, arm)
    trial = w.config(role)
    prior = w.checked(role)
    engine = tr.Student(thinking=True, role=role, direct=True)
    prompts = s.inputs(engine)
    with torch.no_grad():
        seed = next(iter(w.PANELS))
        test = tr.bal.direct(engine.tok, "cuda", seed=seed)
        ids, pts, choices = test
        if digest([v.tolist() for v in (ids, *pts, choices)]) != w.PANELS[seed]:
            raise ValueError("Different verification prompts")

        def probe():
            return {"direct": tr.p.run_layers(engine, test)[:2]}

        original = probe()
        order = w.rankings(engine, tr.batches(engine)["fit"])
        with w.narrow(tr.core.layers_of(engine), order, cfg["schedule"], trial["base"]):
            observed = probe()
            if (
                tr.count(engine) != trial["parameters"]
                or w.measure(observed["direct"], original["direct"]) != prior[arm][0]
            ):
                raise ValueError("Different cut or changed layer states")
            traces = []
            native = s.generate(engine, prompts, traces)
            endings = stop.branch(engine, prompts, native, traces)
            del traces
            tr.same(observed, probe())
        tr.same(original, probe())
        if tr.count(engine) != tr.checked(role)["original"]:
            raise ValueError("Incomplete rollback")
    data = json.loads(json.dumps({"native": native, "endings": endings}))
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, config(role, arm))
    write(marker(role, arm), doc)
    print(role, arm, {key: v[0] for key, v in checked(role, arm).items()}, flush=True)


def report():
    rows = []
    for role, name in tr.LABELS.items():
        if not any(marker(role, k).exists() for k in ARMS):
            continue
        teacher = s.teacher()
        base = stop.checked(role, "cut")
        controls = {"intact": stop.checked(role, "intact"), "uniform": base}
        for arm in (*controls, *ARMS):
            if arm in controls:
                result = controls[arm]
            elif marker(role, arm).exists():
                result = checked(role, arm)
            else:
                continue
            for mode in ("native", "response"):
                before = base[mode][1] & teacher
                correct, hits, _ = result[mode]
                keep = hits & teacher
                rows.append(
                    row(
                        name,
                        arm,
                        stop.LABELS[mode],
                        correct,
                        len(hits),
                        len(keep),
                        len(keep - before),
                        len(before - keep),
                    )
                )
    if not rows:
        return []
    return [
        "### Can a transferred allocation preserve complete answers?",
        "",
        "Compare physical cuts with the same total channel count in each checkpoint. The [answer test](ACTIVATIONS.md#can-a-transferred-allocation-preserve-complete-answers) uses the same 14 pairs as the deadline pilot, with independent generation for each allocation. The 120B teacher solved 13. Gains and losses count teacher successes relative to the uniform cut under the same ending. These tests run in memory.",
        "",
        "| Model | Allocation | Ending | Right /28 | Pairs /14 | Teacher kept /13 | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tr.LABELS)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    run(args.role, args.arm)
