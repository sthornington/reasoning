"""Control for the work-length shift when the first work token changes."""

import subprocess
import sys
from pathlib import Path

import dense_opening_report as screen
import dense_opening_trial as n
import dense_partial_report as r
from binding_portable import checksum
from followups import row
from skills_probe import digest

m, t, p = n.m, n.t, n.p
ROOT = m.ROOT / "length"
EXE = ROOT / "fixed"
READY = ROOT / "build.json"
REPLAY, OWN = "replay", "own"
ARMS = (OWN, m.FULL, m.OTHER)
TITLE = "### Does the first choice help with equally long work?"


def source():
    code = n.source()

    def change(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Check base source")
        code = code.replace(old, new)

    change(
        "int fixed_opening = -1;",
        """int fixed_opening = -1;
bool equal_work = false;

int choose_work(const float *s, int width, int position, bool force) {
    if(!force || position>=cap) return int(std::max_element(s,s+width)-s);
    // Keep the native, lower-index tie break, excluding only EOS and work closure.
    int best=0;
    for(int i=1;i<width;i++)
        if(i!=eos && i!=boundary[0] && s[i]>s[best]) best=i;
    return best;
}
void check_length() {
    float a[40]={};
    a[eos]=5; a[35]=6; a[12]=2; a[36]=2;
    require(choose_work(a,40,0,true)==12,"Initial work");
    require(choose_work(a,40,cap-1,true)==12,"Last work");
    require(choose_work(a,40,cap,true)==35,"Boundary");
    require(choose_work(a,40,0,false)==35,"Original");
    a[35]=0;
    require(choose_work(a,40,cap+3,true)==eos,"Answer end");
}
""",
    )
    change("    test_policy();", "    test_policy(); check_length();")
    change("require(argc==4,", "require(argc==5,")
    change(
        "fixed_opening=std::stoi(argv[3]);",
        """fixed_opening=std::stoi(argv[3]);
    require(std::string(argv[4])=="0" || std::string(argv[4])=="1","Unknown work condition");
    equal_work=std::string(argv[4])=="1";""",
    )
    change("int next(int index) {", "int next(int index,int position) {")
    change(
        "auto *best=std::max_element(scores,scores+llama_vocab_n_tokens(vocab));",
        "auto *best=scores+choose_work(scores,llama_vocab_n_tokens(vocab),position,equal_work);",
    )
    change("? next(-1) :", "? next(-1,0) :")
    change("replies[i].step(next(i-lanes))", "replies[i].step(next(i-lanes,t))")
    return code


def runtime():
    return {
        "driver": checksum(Path(__file__)),
        "source": digest(source()),
        "original": n.runtime(),
    }


def built(path=READY):
    data = t.c.load(path, runtime())
    if data != {"binary": checksum(EXE)}:
        raise ValueError("Changed runner")
    return data


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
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
    if arm not in (REPLAY, *ARMS):
        raise ValueError("Unknown condition")
    return ROOT / (arm + ".json")


def setup(arm, panel):
    marker(arm)
    cfg, views, ids, paths = n.setup(
        arm if arm in (m.FULL, m.OTHER) else m.RESET, panel
    )
    cfg.update(duration_driver=runtime(), duration_runner=built(), fixed=arm != REPLAY)
    for mode, (plan, _) in views.items():
        plan.update(
            role=f"duration-{arm}-{mode}",
            fixed=cfg["fixed"],
            duration_runner=cfg["duration_runner"],
        )
    return cfg, views, ids, paths


def fixed(seq):
    if len(seq) != 224 or any(v[3] != "limit" or not 744 < v[1] <= 768 for v in seq):
        raise ValueError("Unequal work positions")


def validate(arm, records, views):
    if arm == REPLAY:
        return n.verify(records, views, m.RESET)
    hits = n.old.check_orders(records, views)
    for mode in p.ORDERS:
        fixed(n.sequence(records[mode]))
    return hits


def checked(arm, panel):
    layout = setup(arm, panel)
    n.old.verify(layout)
    cfg, views, *_ = layout
    records = t.c.load(marker(arm), cfg)
    return cfg, validate(arm, records, views), records


def run(arm):
    path = marker(arm)
    panel = t.study()
    if path.exists():
        return checked(arm, panel)
    n.old.checked(n.z.SELF, panel)
    layout = setup(arm, panel)
    n.old.verify(layout)
    cfg, views, ids, paths = layout
    log = path.with_suffix(".log")
    cmd = [str(EXE), *map(str, paths), str(cfg["choice"]), str(int(cfg["fixed"]))]
    with (
        log.open("w") as err,
        subprocess.Popen(
            cmd,
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            records = n.shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Placement drift")
    for item in records.values():
        item["buffers"] = p.budgets(text, n.z.SELF, adapter=True)
        item["checksum"] = digest(item)
    n.old.verify(layout)
    if cfg["duration_runner"] != built() or cfg["duration_driver"] != runtime():
        raise ValueError("Changed program")
    t.c.save(path, cfg, records, lambda file: validate(arm, t.c.load(file, cfg), views))
    print(
        "Verified",
        arm,
        "work length and paths",
        sum(map(bool, records[n.old.b.CHANGED]["divergence"])),
        flush=True,
    )


def report():
    if not READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "In this [length control](ACTIVATIONS.md#does-the-opening-matter-at-the-same-work-length) Self generates exactly 741 work tokens before a compulsory boundary and up to 24 final answer tokens. It cannot stop work early. This changes the generation policy. A forced continuation may be unproductive.",
        "",
    ]
    if not marker(m.FULL).exists() or not marker(OWN).exists():
        return lines + ["The length comparison is pending.", ""]
    panel = t.study()
    teacher = t.teacher(panel)[t.N :]
    decisions = {}
    cost = []
    for arm in ARMS:
        if not marker(arm).exists():
            continue
        cfg, _, orders = checked(arm, panel)
        if any(orders[n.old.b.CHANGED]["divergence"]):
            return lines + [
                "Paths varied with order. Withholding the comparison pending investigation.",
                "",
            ]
        decisions[arm] = n.sequence(orders[n.old.b.FIRST])[t.N :]
        for order in p.ORDERS:
            cost.append(
                row(arm, order, f"{cfg['bytes']:,}", *r.parallel.cost(orders[order]))
            )
    scores = []
    for arm, comparison in decisions.items():
        if arm == m.FULL:
            continue
        data, _ = screen.tally(
            panel[0][t.N :], teacher, decisions[m.FULL], comparison
        )
        for split, (_, total, kept, missing, gained, lost) in data:
            scores.append(
                row(
                    arm, split, total, kept - gained + lost, kept, missing, gained, lost
                )
            )
    return lines + [
        "Only teacher successes on the 128 withheld questions count here. Own begins with Self's first choice. Common and alternate use the two fixed tokens. Gains and losses describe common compared with the named opening. Every trajectory repeated after shuffling.",
        "",
        "| Reference | Split | Teacher | Reference kept | Common kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        "Both orders include all 224 prompts for resource measurements. All use the same 3,245,718,528 parameters. Total lengths differ only in the final answer.",
        "",
        "| Opening | Order | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|",
        *cost,
        "",
    ]


def jobs():
    from campaign import Work

    cmd = (*t.c.d.job().command[:-2], "dense_opening_length.py")
    yield Work("opening-length-build", READY, (*cmd, "build"), (n.READY,))
    for arm in (REPLAY, *ARMS):
        deps = (
            (n.marker(m.RESET),)
            if arm == REPLAY
            else (marker(REPLAY), n.marker(m.FULL))
        )
        yield Work(
            "opening-length-" + arm, marker(arm), (*cmd, arm), (READY, m.DONE, *deps)
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
