"""Independent deployment checks for the down projection variants."""

import sys

import dense_output_stack as stack
from width_study import read

fit, t = stack.fit, stack.t
d = fit.d
RESET = "out-reload"
PANELS = {"tools": (*stack.ORDER, RESET), "reserve": (*fit.ARMS, RESET)}


def marker(k, mode):
    if k not in PANELS[mode]:
        raise ValueError("Unknown test")
    return fit.ROOT / mode / (k + ".json")


def config(k, mode):
    marker(k, mode)
    base = t.config(d.PACKED, mode)
    if k == RESET:
        return base
    files = stack.records() if mode == "tools" else fit.records()["files"]
    return dict(base, role="dense-" + k, adapter=files[k]["sha256"])


def checked(k, mode, file=None):
    doc = read(file or marker(k, mode))
    cfg = config(k, mode)
    scores = t.groups(doc, cfg)
    if k == RESET:
        t.checked(d.PACKED, mode)
        if t.replay(doc, cfg["mode"]) != t.replay(
            read(t.marker(d.PACKED, mode)), cfg["mode"]
        ):
            raise ValueError("Nonrepeatable baseline")
    return scores


def run(k, mode):
    if marker(k, mode).is_file():
        checked(k, mode)
        return
    if k == RESET:
        adapter = t.trained.path("plain") if mode == "tools" else None
    else:
        adapter = stack.path(k) if mode == "tools" else fit.path(k)
    t.evaluate(k, mode, d.model(d.PACKED), marker(k, mode), adapter, config, checked)


def jobs(mode):
    from campaign import Work

    if mode == "tools":
        yield Work(
            "down-residual-fit",
            fit.DONE,
            ("./torch-run", "dense_output_fit.py"),
            (fit.f.marker(d.PACKED), d.TRACED),
        )
        yield Work(
            "down-residual-stack",
            stack.DONE,
            ("./torch-run", "dense_output_stack.py"),
            (fit.DONE, t.trained.DONE),
        )
    for i, k in enumerate(PANELS[mode]):
        deps = [fit.DONE, t.marker(d.PACKED, mode)]
        if mode == "tools":
            deps.append(stack.DONE)
        else:
            deps.extend([marker(RESET, "tools"), t.L.INPUTS, t.TEACHER])
        if i:
            deps.append(marker(PANELS[mode][i - 1], mode))
        yield Work(
            "down-residual-" + mode + "-" + k,
            marker(k, mode),
            (*d.job().command[:-2], "dense_output_trial.py", k, mode),
            tuple(deps),
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
