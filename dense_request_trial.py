"""Test the two new lookup directions and undo them to the exact Joint export."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_action_parent as parent
import dense_request_fit as f
from binding_portable import checksum
from width_study import read

broad = parent.compact
action = broad.action
joint, t = action.f.JOINT, action.t
SCRIPT = "dense_request_trial.py"
PLAY = "play"


def marker(k, arm, panel):
    if arm not in f.ARMS or panel not in (*t.PANELS, PLAY):
        raise ValueError("Unknown request correction")
    return f.marker(k).parent / panel / (arm + ".json")


def layout(k, arm, panel):
    marker(k, arm, panel)
    cfg, files = action.layout(k, joint, panel)
    edits = f.checked(k)["edits"]
    if arm != f.RESET:
        rec = edits[arm]
        if any(cfg[q] != rec[q] for q in ("bytes", "model", "parameters")):
            raise ValueError("Different deployment")
        files = (files[0], f.path(k, arm))
        cfg["adapter"] = rec["adapter"]
    cfg.update(
        request=checksum(Path(__file__)),
        correction=read(f.marker(k))["digest"],
        unaltered=read(action.marker(k, joint, panel))["digest"],
        file=f"requests-{k}-{arm}",
        rule=arm,
    )
    if sum(file.stat().st_size for file in files) != cfg["bytes"]:
        raise ValueError("Changed file size")
    return cfg, files


def checked(k, arm, panel, path=None):
    cfg, _ = layout(k, arm, panel)
    data = action.c.load(path or marker(k, arm, panel), cfg)
    ref = action.checked(k, joint, panel)[1] if arm == f.RESET else None
    return cfg, data, t.validate(cfg, data, ref)


@lru_cache(maxsize=1)
def stages():
    # Use the same generation and scoring functions without changing other runs.
    test = parent.isolated(action)
    test.marker, test.layout, test.checked = marker, layout, checked
    play = parent.isolated(broad)
    play.action = test
    play.ARMS = f.ARMS
    play.marker = lambda k, arm: marker(k, arm, PLAY)
    original_layout = play.layout

    def setup(k, arm, study):
        result = original_layout(k, arm, study)
        result[0].update(
            request=checksum(Path(__file__)),
            trained=read(broad.marker(k, joint))["digest"],
        )
        return result

    def score(k, arm, setup, file):
        cfg, results, data = broad.score(k, arm, setup, file)
        if arm == f.RESET:
            play.panel.t.replay_equal(data, read(broad.marker(k, joint))["data"])
        return cfg, results, data

    play.layout, play.score = setup, score
    return test, play


def jobs(panel):
    from campaign import Work

    for arm in f.ARMS:
        for k in f.FILES:
            if panel == PLAY:
                needs = [broad.marker(k, joint)]
            else:
                needs = [action.marker(k, joint, panel), action.e.BUILD]
            needs.append(f.marker(k))
            if panel != t.BOUND:
                needs.append(marker(k, arm, t.BOUND))
            if arm == f.RESET:
                needs.extend(marker(k, q, panel) for q in f.RULES)
            yield Work(
                f"requests-{panel}-{k}-{arm}",
                marker(k, arm, panel),
                (*t.d.CMD[:-1], SCRIPT, k, arm, panel),
                tuple(needs),
            )


def run(k, arm, panel):
    marker(k, arm, panel)
    test, play = stages()
    if panel == PLAY:
        return play.run(k, arm)
    return test.run(k, arm, panel)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
