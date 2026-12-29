"""Control which physical copy reads the fitted tool actions in complete searches."""

import verb_factor as f
import verb_style_trial as a
from inquiry import write
from skills_probe import digest
from width_study import read

m, s = a.m, a.s
ARMS = ("0", "3", "4", "1")


def marker(method, panel):
    m.patch(method)
    if panel not in f.SIZES:
        raise ValueError("Unknown tool panel")
    return m.ROOT / f"copies-{method}-{panel}.json"


def job(method, panel):
    from campaign import Work

    return Work(
        f"verb-copies-{method}-{panel}",
        marker(method, panel),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_style_copies.py",
            method,
            panel,
        ),
        (a.marker(method),),
    )


def config(method, panel):
    marker(method, panel)
    return {
        "version": 1,
        "style": a.config(method),
        "runner": f.config(m.N, panel)["runner"],
        "panel": panel,
        "arms": list(ARMS),
    }


def validate(method, panel, data):
    reference = a.checked(method)[1]["trials"][panel]
    return f.replay(panel, data, reference, ARMS)


def checked(method, panel):
    doc = read(marker(method, panel))
    if doc["config"] != config(method, panel) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed copy test")
    return validate(method, panel, doc["data"])


def run(method, panel):
    cfg = config(method, panel)
    patch = a.payload(cfg["style"])
    file = marker(method, panel)
    data = s.run_packet(
        cfg["style"]["model"],
        file,
        f.build(),
        f.Probe,
        lambda server: f.compare(server, panel, ARMS),
        patch,
    )
    result = validate(method, panel, data)
    if config(method, panel) != cfg or a.payload(cfg["style"]) != patch:
        raise ValueError("Changed fitted rows or model")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    if checked(method, panel) != result:
        raise ValueError("Failed replay")
    print(method, panel, len(result), "arms verified")


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
