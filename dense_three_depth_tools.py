"""Autonomous evidence tests for the expanded fit and physical depth cuts."""

import sys
from functools import cache
from pathlib import Path

import dense_three_bridge_tools as original
import dense_three_depth_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, c, j = trial.b, trial.c, trial.j
s = original.s
ROOT = trial.ROOT / "tools"
BUILD = ROOT / "build.json"
SCRIPT = Path(__file__)
ORDER = (trial.ORIGINAL, "keep4", "cost4", "keep7", "cost7", trial.RESET)


def binary(n):
    return ROOT / ("tools" + str(n)) if n else original.EXE


def source(n):
    text = original.program()
    if (
        n not in trial.f.COUNTS
        or text.count("llama_model_n_layer(model) == 26") != 1
        or text.count("l_out-25") != 1
    ):
        raise ValueError("Unrecognized tools runner")
    return text.replace(
        "llama_model_n_layer(model) == 26", f"llama_model_n_layer(model) == {26 - n}"
    ).replace("l_out-25", f"l_out-{25 - n}")


def spec():
    return {
        "driver": checksum(SCRIPT),
        "trial": checksum(trial.SCRIPT),
        "original": original.built(),
        "runners": [digest(source(n)) for n in trial.f.COUNTS],
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for n in trial.f.COUNTS:
        if checksum(binary(n)) != doc[str(n)] or binary(n).with_suffix(
            ".cpp"
        ).read_text() != source(n):
            raise ValueError("Tool runner changed")
    return doc


def build():
    if BUILD.exists():
        return built()
    cfg = spec()
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {}
    for n in trial.f.COUNTS:
        exe = binary(n)
        cpp = exe.with_suffix(".cpp")
        cpp.write_text(source(n))
        b.d.source.f.d.h.stage().z.RUNNER.build(cpp, exe)
        doc[str(n)] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


def config(name):
    n, ref, _, vector = trial.deployment(name)
    return {
        "model": ref,
        "removed": n,
        "arm": name,
        "binary": built(),
        "reference": original.config(b.MAIN),
        "fit": read(c.READY)["digest"],
        "cuts": read(trial.f.READY)["digest"],
        "vector": b.checked_files()["vectors"][vector],
    }


def adapter(name):
    _, ref, paths, _ = trial.deployment(name)
    return c.w.base()[0], ref, paths


class Engine(original.Engine):
    """The inherited request validator checks all three rounds on reopening."""

    def generate(self, requests, limit):
        if limit != 24 or not 0 < len(requests) <= 144 or len(self.records) >= 3:
            raise ValueError("Bad tool round")
        seq = [list(s.s.mac_core.render(*request).encode()) for request in requests]
        n, _, paths, vector = trial.deployment(self.name)
        path = stage().batches(self.name, self.label, len(self.records))
        tmp, _ = trial.execute(
            n,
            paths,
            seq + [seq[i] for i in b.d.source.repeats(len(seq))],
            binary(n),
            path,
            b.vector(vector),
        )
        Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
        tmp.replace(path)
        _, items, _, _ = original.collect(path, len(seq))
        self.records.append(
            [digest(seq), checksum(path), checksum(path.with_suffix(".ids"))]
        )
        return [
            (text.strip() if tok[-1] == 2 else "", len(tok), tok[-1] == 2)
            for tok, text in items
        ]


@cache
def stage():
    isolate = j.d.previous.isolate
    z = isolate(original)
    z.ROOT, z.ORDER, z.Engine, z.config = ROOT, ORDER, Engine, config
    z.b = isolate(b)
    z.b.PAD, z.b.RESET, z.b.adapter = trial.ORIGINAL, trial.RESET, adapter
    return z


def jobs():
    from campaign import Work

    yield Work(
        "depth-evidence-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (original.BUILD, trial.BUILD),
    )
    deps = [BUILD, trial.marker(trial.RESET), original.marker(b.RESET)]
    for key in ORDER:
        path = stage().marker(key)
        yield Work(
            "depth-evidence-" + key,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, key),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            stage().run(sys.argv[1])
