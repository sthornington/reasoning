"""Compare stand-alone mixed-width files with the same teacher and tool budgets."""

import argparse
import asyncio
import math

import capacity_mix as m
import fresh_rank as fresh
import gate_trial as g
import trained_order
import work_repeat as repeat
from inquiry import write
from skills_probe import digest
from width_study import read

z = repeat.z
live = z.live
TOOLS = g.t.MODE
PANELS = (*TOOLS, "main", "repeat", "fresh")


def marker(k, task):
    if k not in m.ALL or task not in PANELS:
        raise ValueError("Unknown deployment")
    return m.ROOT / k / (task + ".json")


@trained_order.source_snapshot()
def config(k, task):
    """Share ancestor verification within one check and repeat it after inference."""
    marker(k, task)
    if k in m.RETURN:
        import record_return

        info = record_return.checked()["files"][k]
    elif k in m.RECORD:
        import record_transfer

        info = record_transfer.checked()["files"][k]
    elif k in m.SOURCE_INPUTS:
        import channel_source

        info = channel_source.checked()["files"][k]
    elif k in m.COVERAGE:
        import channel_coverage

        info = channel_coverage.checked()["files"][k]
    elif k in m.DECISION:
        import channel_decision

        info = channel_decision.checked()["files"][k]
    elif k in m.AMPLITUDE:
        import channel_amplitude

        info = channel_amplitude.checked()["files"][k]
    elif k in m.TRANSFER:
        import channel_transfer

        info = channel_transfer.checked()["files"][k]
    elif k in m.PHASE:
        import channel_phase

        info = channel_phase.checked()["files"][k]
    elif k in m.VERBS:
        import verb_rows

        info = verb_rows.checked(int(k.split("-")[1]))["files"][k]
    elif k in m.VOTE:
        import channel_vote

        info = channel_vote.checked(int(k.split("-")[1]))["files"][k]
    elif k in m.CONSENSUS:
        import channel_consensus

        info = channel_consensus.checked(int(k.split("-")[1]))["files"][k]
    elif k in m.SLOTS:
        import channel_slots

        info = channel_slots.checked(int(k.split("-")[1]))["files"][k]
    elif k in m.FEEDBACK:
        import channel_feedback

        info = channel_feedback.checked()["files"][k]
    elif k in m.ROUTES:
        import gain_routes

        info = gain_routes.checked()["files"][k]
    elif k in m.TIMING:
        import channel_contrast

        info = channel_contrast.checked(channel_contrast.TIMING[k], timing=True)[
            "files"
        ][k]
    elif k in m.CONTRAST:
        import channel_contrast

        info = channel_contrast.checked(channel_contrast.GROUP[k])["files"][k]
    elif k in m.WIDE_JOINT:
        import channel_wide

        info = channel_wide.file(k)
    elif k in m.GAIN:
        import evidence_gain

        info = evidence_gain.checked()["files"][k]
    elif k in m.MATCH:
        import evidence_weight

        info = evidence_weight.checked()["files"][k]
    elif k in m.PREFIX:
        import capacity_prefix

        info = capacity_prefix.checked()["files"][k]
    elif k in m.LEVELS:
        import capacity_codes

        info = capacity_codes.checked()["files"][k]
    elif k in m.UNIFORM:
        import channel_joint

        info = channel_joint.checked()["files"][k]
    elif k in m.LESSON:
        import capacity_lessons

        info = capacity_lessons.checked()["files"][k]
    elif k in m.RAW:
        import capacity_cross

        info = capacity_cross.checked()["files"][k]
    else:
        info = m.checked()["files"][k]
    model = {
        "role": k,
        "model": info["sha256"],
        "runtime": m.runtime.checked(),
        "widths": info["widths"],
    }
    if task in TOOLS:
        cat = read(g.h.x.h.SNAPSHOT)
        g.h.x.h.validate(cat)
        return {
            **model,
            "budget": TOOLS[task],
            "mode": task,
            "batch": g.e.pr.BATCH,
            "sources": digest(cat),
            "first": g.t.task.design(cat),
            "second": g.inputs(cat),
        }
    cfg = live.spec(z.t.BASE, z.MODE)
    if task in ("repeat", "fresh"):
        bench = fresh if task == "fresh" else repeat
        qs, games = bench.panel()
        cfg.update(
            cases=digest(qs),
            layouts=digest((live.GAME, games)),
            inputs=bench.PINNED,
            seed=bench.SEED,
        )
    return {**cfg, **model}


def tools(k, mode, plan, *, output=None, model_path=None):
    file = marker(k, mode) if output is None else output
    log = file.with_suffix(".log")
    slots = plan["batch"]
    with (
        log.open("w") as out,
        g.e.server(
            m.path(k) if model_path is None else model_path,
            str(m.runtime.SERVER),
            slots=slots,
            log=out,
            show_buffers=True,
            context_per_slot=g.e.pr.CONTEXT,
        ) as client,
    ):
        g.e.pr.check_template(client)

        def run(evaluate):
            student = g.e.Student(client, mode, slots)
            rows = asyncio.run(evaluate(student, mode))
            return {"rows": rows, "seconds": sum(x[-1] for x in student.engine.calls)}

        first = run(g.t.task.evaluate)
        second = run(g.evaluate)
    data = {
        "first": first,
        "second": second,
        "buffers": g.e.buffers(log.read_text(errors="replace")),
    }
    score(data, plan)
    write(file, {"config": plan, "data": data, "digest": digest(data)})


def score(data, plan):
    if (
        set(data["buffers"]) != {"model", "compute", "KV"}
        or not all(0 < v < 1e5 for v in data["buffers"].values())
        or not all(0 < data[key]["seconds"] < 1e5 for key in ("first", "second"))
    ):
        raise ValueError("Missing resource costs")
    cat = read(g.h.x.h.SNAPSHOT)
    first = g.t.task.score(data["first"]["rows"], plan["mode"], cat, keep_reading=True)
    second = g.score(data["second"]["rows"], plan["mode"])
    return {"first": first, "second": second}


def checked(k, task):
    cfg = config(k, task)
    doc = read(marker(k, task))
    if task in TOOLS:
        if cfg != doc["config"] or doc["digest"] != digest(doc["data"]):
            raise ValueError("Changed tool trial")
        return score(doc["data"], cfg), doc["data"]
    import reconstruction_report as rec

    if task == "repeat":
        repeat.cached()
    if task == "fresh":
        fresh.validate(read(fresh.INPUTS))
        result = repeat.summary(doc, cfg, tasks=fresh.panel())
    else:
        result = rec.ua.summary(doc, cfg, task)
    if not all(math.isfinite(v) and v > 0 for v in doc["buffers"].values()):
        raise ValueError("Invalid memory costs")
    return result, doc


def run(k, task):
    cfg = config(k, task)
    file = marker(k, task)
    file.parent.mkdir(exist_ok=True, parents=True)

    def verify():
        if m.checksum(m.path(k)) != cfg["model"] or config(k, task) != cfg:
            raise ValueError("Changed model or runtime")

    verify()
    if task in TOOLS:
        tools(k, task, cfg)
    else:
        inputs = None
        if task == "fresh":
            inputs = (*fresh.panel(), fresh.validate(read(fresh.INPUTS)))
        elif task == "repeat":
            inputs = (*repeat.panel(), repeat.cached())
        live.run_plan(
            file,
            cfg,
            model_path=m.path(k),
            executable=m.runtime.SERVER,
            panel_inputs=inputs,
        )
    verify()
    scores, _ = checked(k, task)
    if task in TOOLS:
        print(
            k,
            task,
            len(scores["first"]["tools"]),
            len(scores["second"]["minimal"]),
            flush=True,
        )
    else:
        print(k, task, len(scores["pairs"]), len(scores["wins"]), flush=True)


def jobs(task, files=m.FILES):
    import capacity_codes
    import capacity_cross
    import capacity_lessons
    import channel_joint
    from campaign import Work

    for k in files:
        source = m.DONE
        if k in m.RETURN:
            import record_return

            source = record_return.DONE
        if k in m.RECORD:
            import record_transfer

            source = record_transfer.DONE
        if k in m.SOURCE_INPUTS:
            import channel_source

            source = channel_source.DONE
        if k in m.COVERAGE:
            import channel_coverage

            source = channel_coverage.DONE
        if k in m.DECISION:
            import channel_decision

            source = channel_decision.DONE
        if k in m.AMPLITUDE:
            import channel_amplitude

            source = channel_amplitude.DONE
        if k in m.TRANSFER:
            import channel_transfer

            source = channel_transfer.DONE
        if k in m.PHASE:
            import channel_phase

            source = channel_phase.DONE
        if k in m.VERBS:
            import verb_rows

            source = verb_rows.marker(int(k.split("-")[1]))
        if k in m.VOTE:
            import channel_vote

            source = channel_vote.done(int(k.split("-")[1]))
        if k in m.CONSENSUS:
            import channel_consensus

            source = channel_consensus.done(int(k.split("-")[1]))
        if k in m.SLOTS:
            import channel_slots

            source = channel_slots.done(int(k.split("-")[1]))
        if k in m.FEEDBACK:
            import channel_feedback

            source = channel_feedback.DONE
        if k in m.ROUTES:
            import gain_routes

            source = gain_routes.DONE
        if k in m.TIMING:
            import channel_contrast

            source = channel_contrast.marker(channel_contrast.TIMING[k], timing=True)
        if k in m.CONTRAST:
            import channel_contrast

            source = channel_contrast.marker(channel_contrast.GROUP[k])
        if k in m.WIDE_JOINT:
            import channel_wide

            source = channel_wide.DONE
        if k in m.GAIN:
            import evidence_gain

            source = evidence_gain.DONE
        if k in m.MATCH:
            import evidence_weight

            source = evidence_weight.DONE
        if k in m.PREFIX:
            import capacity_prefix

            source = capacity_prefix.DONE
        if k in m.RAW:
            source = capacity_cross.DONE
        if k in m.UNIFORM:
            source = channel_joint.DONE
        if k in m.LESSON:
            source = capacity_lessons.DONE
        if k in m.LEVELS:
            source = capacity_codes.DONE
        deps = [source, m.runtime.DONE]
        if task in TOOLS:
            deps.extend(
                [
                    g.h.x.h.SNAPSHOT,
                    g.t.task.marker("teacher", task),
                    g.marker("teacher", task),
                ]
            )
        elif task == "main":
            deps.extend([live.INPUTS, z.marker("teacher")])
        elif task == "fresh":
            deps.extend([fresh.INPUTS, fresh.marker("teacher")])
        else:
            deps.extend([repeat.INPUTS, repeat.marker("teacher")])
        if task != "direct":
            deps.append(marker(k, "direct"))
        yield Work(
            f"{k}-{task}",
            marker(k, task),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "capacity_live.py",
                k,
                task,
            ),
            tuple(deps),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=m.ALL)
    parser.add_argument("task", choices=PANELS)
    args = parser.parse_args()
    run(args.key, args.task)
