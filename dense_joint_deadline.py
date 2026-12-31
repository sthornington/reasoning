"""Give a dense file a real answer window before a shorter deadline."""

import subprocess
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_joint_trial as b
from binding_portable import checksum
from width_study import read

j, d = b.j, b.d
trial = d.previous.previous
p = trial.p
copy = d.previous.isolate
BUDGETS = (128, 256, 512, 768)
FILES = (j.JOINT, j.RESTORE)
ROOT = j.ROOT / "deadline"
BUILT = ROOT / "built.json"
SCRIPT = Path(__file__)


def cap(limit):
    if limit not in BUDGETS:
        raise ValueError("Unsupported allowance")
    return limit - p.live.reserve.LIMIT - len(p.live.reserve.END)


def source(limit):
    original = p.CPP.read_text()
    if (
        original.count("cap=741, allowance=768") != 1
        or original.count("forced.begin==744") != 1
    ):
        raise ValueError("Different forced exit")
    return original.replace(
        "cap=741, allowance=768", f"cap={cap(limit)}, allowance={limit}"
    ).replace("forced.begin==744", f"forced.begin=={limit - 24}")


def exe(limit):
    cap(limit)
    return ROOT / ("reply-" + str(limit))


def runtime():
    return {
        "parent": p.runtime(),
        "code": checksum(SCRIPT),
        "bridge": checksum(Path(b.__file__)),
        "budgets": list(BUDGETS),
        "scoring": checksum(Path(trial.__file__)),
    }


def built(file=BUILT):
    doc = j.c.load(file, runtime())
    if doc != {str(k): checksum(exe(k)) for k in BUDGETS} or any(
        exe(k).with_suffix(".cpp").read_text() != source(k) for k in BUDGETS
    ):
        raise ValueError("Changed budget runner")
    return doc


def build():
    if BUILT.exists():
        return built()
    if source(768) != p.CPP.read_text():
        raise ValueError("Unmatched rollback")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = runtime()
    doc = {}
    for k in BUDGETS:
        path = exe(k)
        src = path.with_suffix(".cpp")
        src.write_text(source(k))
        p.p.BUILD.build(src, path)
        if (
            subprocess.check_output([str(path)], env=p.env(), text=True)
            != "Policy checked\n"
        ):
            raise ValueError("Unverified reserve")
        doc[str(k)] = checksum(path)
        print("Verified policy", k, flush=True)
    j.c.save(BUILT, cfg, doc, built)


def response(line, k):
    tag, state, used, done, diff, encoded = line.split()
    n = int(used)
    if (
        tag != "FINAL"
        or state not in ("limit", "early", "closed")
        or done not in ("0", "1")
        or not 1 <= n <= k
        or not -1 <= int(diff) <= k
        or (state == "limit" and n <= k - 24)
        or (done == "0" and encoded != "-")
    ):
        raise ValueError("Invalid deadline response")
    pred = (
        ""
        if encoded == "-"
        else bytes.fromhex(encoded).decode(errors="replace").strip()
    )
    return p.live.reserve.Reply(pred, n, done == "1", state), int(diff)


def marker(k, w, m):
    cap(k)
    if m not in FILES:
        raise ValueError("Unexpected adapter")
    return ROOT / (j.key(w, m) + "-" + str(k) + ".json")


def reference(w, m):
    return d.marker(d.KEY, w) if m == j.RESTORE else b.marker(w, m)


def compared(a, z):
    def select(doc):
        return (
            doc["rows"],
            doc["games"],
            [v for _, batch in doc["calls"] for v in batch],
            doc.get("divergence"),
        )

    return set(a) == set(z) == set(p.ORDERS) and all(
        select(a[k]) == select(z[k]) for k in p.ORDERS
    )


def layout(k, w, m, study=None):
    marker(k, w, m)
    bench = d.draw().suite()
    study = study or bench.dataset()
    bench.teacher(study)
    cfg = b.identities(w, m)
    previous = read(reference(w, m))
    views, ids = trial.views(d.KEY, w, study)
    native = {"binary": built()[str(k)]}
    orders = {}
    for mode, (plan, inputs, ig) in views.items():
        old = previous["data"][mode]["plan"]
        if any(old[f] != cfg[f] for f in ("model", "adapter")) or any(
            old[f] != plan[f]
            for f in (
                "cases",
                "layouts",
                "budget",
                "controller",
                "batch",
                "inputs",
                "native",
            )
        ):
            raise ValueError("Different baseline")
        new = {
            **plan,
            "role": f"deadline-{w}-{m}-{k}-{mode}",
            "adapter": cfg["adapter"],
            "native": native,
            "budget": k,
            "controller": [cap(k), p.live.reserve.END, 24],
        }
        bench.live.verify_panel_inputs(new, inputs)
        orders[mode] = new, inputs, ig
    cfg.update(
        driver=checksum(Path(trial.__file__)),
        runtime=runtime(),
        registration=study[1]["digest"],
        teacher=read(d.TEACHER)["checksum"],
        plans={mode: y[0] for mode, y in orders.items()},
        reference=previous["digest"],
    )
    return cfg, orders, ids, *j.files(w, m)


@cache
def runner(k):
    # Copy the original scorer and controller into an isolated namespace.
    x = copy(trial)
    x.f = d.draw().suite()
    q = x.p = copy(p)
    q.live = copy(p.live)
    q.b = copy(p.b)
    q.b.live = q.live
    q.live.BUDGET = k
    q.live.reserve = SimpleNamespace(
        CAP=cap(k), LIMIT=24, END=p.live.reserve.END, Reply=p.live.reserve.Reply
    )
    q.EXE = exe(k)
    q.built = lambda: {"binary": built()[str(k)]}
    q.runtime = runtime
    q.prediction = lambda line: response(line, k)
    validate = q.checked

    def checked(m, file, setup):
        results, doc = validate(m, file, setup)
        if k == 768:
            w = setup[0]["label"].removesuffix("-" + m)
            if not compared(doc, read(reference(w, m))["data"]):
                raise ValueError("Full budget failed to repeat")
        return results, doc

    q.checked = checked
    x.marker = lambda w, m: marker(k, w, m)
    x.layout = lambda w, m, study=None: layout(k, w, m, study)
    return x


def jobs():
    from campaign import Work

    yield Work(
        "deadline-build",
        BUILT,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (j.DONE, p.READY),
    )
    for k in BUDGETS:
        for w in j.WIDTHS:
            for m in FILES:
                deps = [
                    BUILT,
                    reference(w, m),
                    j.DONE,
                    d.TEACHER,
                    d.INPUTS,
                    d.SEAL,
                    p.READY,
                ]
                if k == 768:
                    deps.extend(marker(i, w, m) for i in BUDGETS[:-1])
                yield Work(
                    "deadline-" + str(k) + "-" + j.key(w, m),
                    marker(k, w, m),
                    (*j.c.d.job().command[:-2], SCRIPT.name, str(k), w, m),
                    tuple(deps),
                )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            k, w, m = sys.argv[1:]
            runner(int(k)).run(w, m)
