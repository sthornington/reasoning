"""Test frozen, question-independent openings in one loaded dense student."""

import subprocess
import sys
from pathlib import Path

import dense_finish_site_trial as shared
import dense_opening as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, t, old, z = shared.p, m.t, m.old, m.z
EXE = m.ROOT / "constant"
READY = EXE.with_suffix(".json")


def source():
    text = p.CPP.read_text()

    def change(a, b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError("Check native source")
        text = text.replace(a, b)

    change("struct Decoder {", "int fixed_opening = -1;\nstruct Decoder {")
    change(
        'require(argc==3,"Expected model and adapter");',
        """require(argc==4,"Expected model, adapter and first token");
    fixed_opening=std::stoi(argv[3]);
    require(fixed_opening==-1 || (fixed_opening>=3 && fixed_opening<131072 &&
        fixed_opening!=34 && fixed_opening!=35),"Invalid work token");""",
    )
    change(
        "if(i<n) replies[i].step(next(-1));",
        "if(i<n) replies[i].step(fixed_opening==-1 ? next(-1) : fixed_opening);",
    )
    return text


def runtime():
    return {
        "driver": checksum(Path(__file__)),
        "source": digest(source()),
        "base": p.runtime(),
        "collector": checksum(Path(shared.__file__)),
    }


def built(path=READY):
    data = t.c.load(path, runtime())
    if data != {"binary": checksum(EXE)}:
        raise ValueError("Native runner changed")
    return data


def build():
    if READY.exists():
        return built()
    m.ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    p.p.BUILD.build(cpp, EXE)
    if (
        subprocess.check_output([str(EXE)], env=p.env(), text=True)
        != "Policy checked\n"
    ):
        raise ValueError("Controller failed")
    t.c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def marker(arm):
    if arm not in m.ARMS:
        raise ValueError("Unregistered condition")
    return m.ROOT / (arm + ".json")


def choice(arm):
    marker(arm)
    return -1 if arm == m.RESET else m.checked()["tokens"][m.ARMS.index(arm)]


def setup(arm, panel):
    token = choice(arm)
    cfg, views, ids, paths = old.setup(z.SELF, panel)
    cfg.update(
        choice=token,
        opening=read(m.DONE)["digest"],
        runner_override=runtime(),
        engine=built(),
        baseline=read(old.marker(z.SELF))["digest"],
    )
    for mode, (plan, _) in views.items():
        plan.update(
            role="opening-" + arm + "-" + mode, opening=token, engine=cfg["engine"]
        )
    return cfg, views, ids, paths


def sequence(record):
    calls = [entry for _, batch in record["calls"] for entry in batch]
    return [
        [r["pred"], n, r["done"], state]
        for r, (n, state) in zip(record["rows"], calls, strict=True)
    ]


def verify(data, views, arm):
    solved = old.check_orders(data, views)
    if arm == m.RESET:
        baseline = read(old.marker(z.SELF))["data"]
        for mode in p.ORDERS:
            if sequence(data[mode]) != sequence(baseline[mode]):
                raise ValueError("Independent reset failed")
    return solved


def checked(arm, panel):
    layout = setup(arm, panel)
    old.verify(layout)
    cfg, views, *_ = layout
    data = t.c.load(marker(arm), cfg)
    return cfg, verify(data, views, arm), data


def run(arm):
    path = marker(arm)
    panel = t.study()
    if path.exists():
        return checked(arm, panel)
    old.checked(z.SELF, panel)
    layout = setup(arm, panel)
    old.verify(layout)
    cfg, views, ids, paths = layout
    log = path.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(EXE), *map(str, paths), str(cfg["choice"])],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            data = shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong device")
    for doc in data.values():
        doc["buffers"] = p.budgets(text, z.SELF, adapter=True)
        doc["checksum"] = digest(doc)
    old.verify(layout)
    if cfg["engine"] != built() or choice(arm) != cfg["choice"]:
        raise ValueError("Opening changed")
    t.c.save(path, cfg, data, lambda file: verify(t.c.load(file, cfg), views, arm))
    print(
        "Verified fixed opening",
        arm,
        "changed paths",
        sum(map(bool, data[old.b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*t.c.d.job().command[:-2], "dense_opening_trial.py")
    yield Work("opening-build", READY, (*cmd, "build"), (p.READY,))
    for arm in (m.RESET, m.FULL, m.OTHER):
        previous = () if arm == m.RESET else (marker(m.RESET),)
        yield Work(
            "opening-" + arm,
            marker(arm),
            (*cmd, arm),
            (m.DONE, READY, old.marker(z.SELF), *previous),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
