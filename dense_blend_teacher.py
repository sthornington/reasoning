"""Retry the registered 120B panel with a smaller vLLM cache on unified memory."""

import dense_blend_draw as d

FRACTION = 0.670


def bounded(job):
    from campaign import Work

    expected = ("./vllm-run", "memory_watch.py", d.FILE.name, "teacher")
    if job.marker != d.TEACHER or job.command != expected:
        raise ValueError("Only the shared projection teacher can use this retry")
    return Work(
        job.key, job.marker, (*expected[:2], "dense_blend_teacher.py"), job.requires
    )


def run(bench, engine):
    study = bench.dataset()
    if d.TEACHER.exists():
        return bench.teacher(study)
    cfg = bench.teacher_plan(study)
    tmp = d.TEACHER.with_suffix(".pending.json")
    print(
        "120B memory fraction",
        FRACTION,
        "batch",
        cfg["batch"],
        "ceiling",
        cfg["budget"],
        flush=True,
    )
    model = engine(context=1536, memory_fraction=FRACTION)
    bench.live.run_plan(tmp, cfg, panel_inputs=study[0], teacher_engine=model)
    scores = bench.teacher(bench.dataset(), tmp)
    tmp.replace(d.TEACHER)
    print("Verified 120B", {key: len(v) for key, v in scores.items()}, flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers
    from teach_large import LargeTeacher

    with report_identifiers():
        run(d.draw().suite(), LargeTeacher)
