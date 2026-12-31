"""Trace the first divergence in calculations after one word of the rule changes."""

import math
import subprocess
import sys
from pathlib import Path

import dense_work_replay as r
from binding_portable import checksum
from skills_probe import digest

p, n, c, g = r.p, r.n, r.c, r.g
ROOT = r.ROOT / "fork"
SITE, SPAN = METHODS = ("site", "span")
# Initial margin, all attention, all feed-forward, then swap and silence per site.
PROBES = [(0, -1), (4, -1), (5, -1)] + [(mode, k) for k in range(52) for mode in (2, 3)]
MODES = ("first", "control", "sixteen", "half")
N, LANES = 224, 12


def paths(method):
    if method not in METHODS:
        raise ValueError("Unknown experiment")
    return ROOT / method, ROOT / (method + ".json")


def source(method):
    paths(method)
    text = n.source()
    header = Path(__file__).with_suffix(".inc").read_text()
    header += Path(__file__).with_name(f"dense_rule_{method}.inc").read_text()

    def change(key, replacement):
        nonlocal text
        if text.count(key) != 1:
            raise ValueError("Check native decoder")
        text = text.replace(key, replacement)

    main = "int main(int argc,char **argv) try {"
    change(main, header + "\n" + main)
    change("    test_policy();", "    test_policy(); check_fork();")
    probe = """
    llama_batch_ext_free(batch);
    llama_free(ctx);
    Transfer transfer;
    cp.cb_eval=trace;
    cp.cb_eval_user_data=&transfer;
    ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx_seq(ctx)>=1536,"No instrumented context");
    batch=llama_batch_ext_init(ctx);
    require(batch && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Lost adapter");
    d.ctx=ctx; d.batch=batch;
    map_sites(d,transfer);"""
    change(
        "while(std::cin>>round>>n) d.group(round,n);",
        'while(std::cin>>round>>n) {require(round==0,"Originals only"); d.group(round,n);}'
        + (probe if method == SITE else "\n    intervene(d);"),
    )
    return text


def config(method):
    return {
        "entry": checksum(Path(__file__)),
        "replay": checksum(Path(r.__file__)),
        "source": digest(source(method)),
        "baseline": n.runtime(),
    }


def built(method, file=None):
    exe, ready = paths(method)
    data = c.load(file or ready, config(method))
    if data != {"binary": checksum(exe)}:
        raise ValueError("Changed executable")
    return data


def build(method):
    exe, ready = paths(method)
    if ready.exists():
        return built(method)
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = exe.with_suffix(".cpp")
    cpp.write_text(source(method))
    p.p.BUILD.build(cpp, exe)
    if (
        subprocess.check_output([str(exe)], env=p.env(), text=True)
        != "Policy checked\n"
    ):
        raise ValueError("Native tests failed")
    c.save(ready, config(method), {"binary": checksum(exe)}, lambda f: built(method, f))


def marker(method, arm):
    paths(method)
    r.marker(arm)
    return ROOT / (method + "-" + arm + ".json")


def paired(ids):
    if len(ids) != N:
        raise ValueError("Unexpected size")
    replacements = set()
    for x, y in zip(ids[::2], ids[1::2], strict=True):
        changes = [(a, b) for a, b in zip(x, y, strict=True) if a != b]
        if len(changes) != 1 or x[-1] != y[-1]:
            raise ValueError("Unaligned questions")
        replacements.update(changes)
    if len(replacements) != 1:
        raise ValueError("Multiple token replacements")


def layout(method, arm, panel):
    paired(panel[1])
    cfg, files, reference = r.layout(arm, panel)
    cfg.update(method=method, runner=built(method), fork=config(method))
    return cfg, files, reference


def response(lines):
    pred, delta = p.prediction(next(lines))
    if delta != -1:
        raise ValueError("Unexpected replay flag")
    return [pred.text, pred.tokens, pred.done, pred.state]


def decode(method, text):
    paths(method)
    lines = iter(text.splitlines())
    if next(lines) != "READY":
        raise ValueError("Missing startup")
    records = [[response(lines)] for _ in range(N)]
    for base in range(0, N, LANES):
        ids = range(base, min(N, base + LANES))
        for i in ids:
            tag, key, start, available, *rest = next(lines).split()
            if tag != method.upper() or key != str(i):
                raise ValueError("Unpaired response")
            records[i].extend([int(start), int(available), list(map(float, rest))])
            if method == SPAN:
                records[i].extend(response(lines) for _ in MODES)
            elif rest:
                raise ValueError("Extra field")
        if method == SITE:
            for mode, site in PROBES:
                for i in ids:
                    if records[i][1] == -1:
                        continue
                    tag, key, m, k, side, margin = next(lines).split()
                    if (tag, int(key), int(m), int(k)) != ("OBS", i, mode, site):
                        raise ValueError("Misordered measurements")
                    records[i][3].append([int(side), float(margin)])
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Rollback missing")
    return records


def validate(method, records, reference):
    paths(method)
    if len(records) != N or len(reference) != N:
        raise ValueError("Incomplete panel")
    for i, (item, original) in enumerate(zip(records, reference, strict=True)):
        reply, pos, left, values, *arms = item
        if reply != original or item[1:3] != records[i ^ 1][1:3]:
            raise ValueError("Original or pair mismatch")
        if not (
            type(pos) is int
            and type(left) is int
            and (
                (pos, left) == (-1, 0)
                or 0 <= pos < pos + left <= min(741, reply[1] - 1)
            )
        ):
            raise ValueError("Not a work fork")
        if method == SITE:
            if arms or len(values) != (len(PROBES) if pos >= 0 else 0):
                raise ValueError("Missing site")
            for side, gap in values:
                if (
                    type(side) is not int
                    or side not in (0, 1, 2)
                    or not math.isfinite(gap)
                    or side == 0
                    and gap > 0
                    or side == 1
                    and gap < 0
                ):
                    raise ValueError("Inconsistent winner")
            continue
        if len(values) != 2 or not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("Bad control gap")
        if len(arms) != len(MODES) or pos < 0 and any(values):
            raise ValueError("Invalid span")
        identical = {}
        lengths = [1, 1, min(16, left), (left + 1) // 2]
        for mode, arm, size in zip(MODES, arms, lengths, strict=True):
            answer, used, done, state = arm
            if (
                type(answer) is not str
                or type(used) is not int
                or not max(0, pos + size) < used <= 768
                or type(done) is not bool
                or not done
                and answer
                or state not in ("closed", "early", "limit")
                or state == "limit"
                and used <= 744
                or pos < 0
                and arm != reply
                or mode != "control"
                and identical.setdefault(size, arm) != arm
            ):
                raise ValueError("Inconsistent span")


def checked(method, arm, panel, file=None):
    cfg, _, original = layout(method, arm, panel)
    records = c.load(file or marker(method, arm), cfg)
    validate(method, records, original)
    if method == SPAN:
        sites = checked(SITE, arm, panel)
        if [x[:3] for x in sites] != [x[:3] for x in records]:
            raise ValueError("Independent divergence check failed")
    return records


def run(method, arm):
    panel = g.study()
    path = marker(method, arm)
    if path.exists():
        return checked(method, arm, panel)
    cfg, files, original = layout(method, arm, panel)
    log = path.with_suffix(".log")
    with log.open("w") as err:
        text = subprocess.check_output(
            [str(paths(method)[0]), *map(str, files), str(cfg["opening"])],
            input=r.encode(panel[1]),
            env=p.env(),
            text=True,
            stderr=err,
        )
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected placement")
    records = decode(method, text)
    validate(method, records, original)
    c.save(path, cfg, records, lambda f: checked(method, arm, panel, f))
    print(
        "Verified",
        method,
        arm,
        sum(x[1] >= 0 for x in records) // 2,
        "pairs",
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_rule_fork.py")
    for method in METHODS:
        yield Work(
            "rule-fork-build-" + method, paths(method)[1], (*cmd, method), (r.READY,)
        )
    for arm in (r.COMMON, r.LOCAL, r.DUAL):
        base = (r.d if arm == r.COMMON else r.ref).marker(arm)
        for method in METHODS:
            needs = [base, paths(method)[1], g.TEACHER]
            if method == SPAN:
                needs.append(marker(SITE, arm))
            yield Work(
                "rule-fork-" + method + "-" + arm,
                marker(method, arm),
                (*cmd, method, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            build(sys.argv[1])
        else:
            run(*sys.argv[1:])
