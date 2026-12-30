"""Independent tool trajectories and 768-token reasoning for the same dense files."""

import sys

import dense_codes as edits
import rule_anchor as trained
import rule_card_live as search
import rule_joint_report as joint
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = edits.d
L = d.prior.live
LAST = "organized-repeat"
ORDER = (
    d.ORIGINAL,
    d.PACKED,
    d.ARMS[0],
    d.ARMS[1],
    d.ARMS[4],
    d.ARMS[2],
    d.ARMS[3],
    LAST,
)
ADAPTED = ("tools", "resident", "year")
MODES = ("direct", "reserve", "ordinary", *ADAPTED)
PANELS = {
    "direct": ORDER,
    "reserve": ORDER,
    "ordinary": (d.ORIGINAL, d.PACKED, d.ARMS[0], d.ARMS[4], LAST),
    "tools": ORDER,
    "year": ORDER,
    "resident": (d.ORIGINAL, d.PACKED, d.ARMS[0], d.ARMS[4], LAST),
}
TEACHER = L.path("teacher", "ordinary")


def marker(k, mode):
    if k not in PANELS[mode] and k not in (
        *d.SUBSETS,
        d.BACK,
        *d.DECISIONS,
        d.RETURN,
        *d.ROW_EDITS,
        *d.FLOW_ORDER,
    ):
        raise ValueError("Unknown comparison")
    return d.ROOT / mode / (k + ".json")


def model(k):
    if k in d.ROW_EDITS:
        import dense_stage

        return dense_stage.path(k)
    if k in (d.BACK, d.RETURN, d.FLOW_RESET):
        return d.model(d.PACKED)
    return d.model(d.ORIGINAL if k == LAST else k)


def info(k):
    if k in d.FLOW:
        import dense_flow_fit

        return dense_flow_fit.records()["files"][k]
    if k in d.ROW_EDITS:
        import dense_stage

        return dense_stage.info(k)
    if k in d.DECISIONS:
        import dense_decision_files

        return dense_decision_files.records()["files"][k]
    if k in d.SUBSETS:
        import dense_select

        return dense_select.records()["files"][k]
    if k in (LAST, d.ORIGINAL):
        return d.source()
    if k in (d.PACKED, d.BACK, d.RETURN, d.FLOW_RESET):
        return d.packed()
    return edits.records()["files"][k]


def config(k, mode):
    marker(k, mode)
    policy = {"tools": "direct", "resident": "reserve", "year": "direct"}.get(
        mode, mode
    )
    if policy == "direct":
        cfg = search.config("intact-restored", "year" if mode == "year" else policy)
        if (
            cfg["model"] != d.WEIGHTS
            or cfg["adapter"] is not None
            or (mode != "year" and cfg["widths"] != [edits.N] * 26)
            or cfg["mode"] != "direct"
            or cfg["budget"] != 24
        ):
            raise ValueError("Incompatible source")
    else:
        cfg = L.spec(d.prior.t.INTACT, "reserve")
        if cfg["model"] != d.WEIGHTS:
            raise ValueError("Different reference")
        cfg.update(
            runtime=search.c.m.runtime.checked(), teacher=read(TEACHER)["checksum"]
        )
    if mode in ADAPTED:
        if trained.config()["model"] != d.WEIGHTS:
            raise ValueError("Different adapter parent")
        cfg["adapter"] = trained.checked()["plain"]["sha256"]
    return {
        **cfg,
        "mode": policy,
        "role": "dense-" + k,
        "model": info(k)["model"],
        "method": "native-codes-plain" if mode in ADAPTED else "native-codes",
    }


def groups(doc, cfg):
    if cfg["mode"] == "direct":
        data = doc["data"]
        if doc["config"] != cfg or digest(data) != doc["digest"]:
            raise ValueError("Changed search")
        if cfg["panel"] == "year":
            result = search.year.other.categories(search.results("year", data, cfg))
            return {k: v[1] for k, v in result.items()}
        result = (
            search.results("direct", data, cfg)
            if cfg["adapter"]
            else search.c.score(data, cfg)
        )
        scores = joint.categories("direct", result)
        return {
            "search": scores["All searches"][1],
            "reading": scores["All readings"][1],
        }
    _, pairs, domains = L.check(doc, cfg)
    h = {key: {q for q in rows if pairs[q]} for key, rows in domains.items()}
    h["unaided"] = set.union(*(vals for k, vals in h.items() if k != "evidence"))
    h["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return h


def replay(doc, mode):
    if mode == "direct":
        return [doc["data"][key]["rows"] for key in ("first", "second")]
    return [doc["rows"], doc["games"], [v for _, calls in doc["calls"] for v in calls]]


def checked(k, mode, file=None):
    cfg = config(k, mode)
    doc = read(file or marker(k, mode))
    scores = groups(doc, cfg)
    if k in (LAST, d.BACK, d.RETURN, d.STAGE_RESET, d.MARGIN_RESET, d.FLOW_RESET):
        parent = d.ORIGINAL if k == LAST else d.PACKED
        checked(parent, mode)
        if replay(doc, cfg["mode"]) != replay(read(marker(parent, mode)), cfg["mode"]):
            raise ValueError("Changed original replies")
    return scores


def run(k, mode):
    adapter = trained.path("plain") if mode in ADAPTED else None
    evaluate(k, mode, model(k), marker(k, mode), adapter, config, checked)


def evaluate(k, mode, path, dest, adapter, configuration, verify):
    cfg = configuration(k, mode)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pending.json")
    if checksum(path) != cfg["model"]:
        raise ValueError("Changed GGUF")
    if cfg["mode"] == "direct":
        data = search.collect(
            cfg["role"], cfg["panel"], path, cfg, adapter, dest.with_suffix(".log")
        )
        write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    else:
        L.run_plan(
            tmp,
            cfg,
            model_path=path,
            executable=search.c.m.runtime.SERVER,
            adapter=adapter,
        )
    if checksum(path) != cfg["model"] or cfg != configuration(k, mode):
        raise ValueError("Changed deployment")
    scores = verify(k, mode, tmp)
    tmp.replace(dest)
    print("Verified", k, mode, {key: len(v) for key, v in scores.items()}, flush=True)


def job(k, mode):
    import campaign

    order = PANELS[mode]
    deps = [d.DONE, d.TRACED]
    if k not in (d.PACKED, d.ORIGINAL):
        deps.append(edits.DONE)
    if k != d.ORIGINAL:
        deps.append(marker(order[order.index(k) - 1], mode))
    if mode in ADAPTED:
        deps.extend([trained.DONE, marker(k, "direct")])
    if mode == "resident":
        deps.extend([marker(k, "tools"), marker(k, "reserve")])
    if mode == "year":
        deps.extend([search.season.marker("teacher"), marker(k, "tools")])
    if mode in ("reserve", "ordinary"):
        deps.extend([TEACHER, L.INPUTS, marker(k, "direct")])
    return campaign.Work(
        "intact-codes-" + mode + "-" + k,
        marker(k, mode),
        (*d.job().command[:-2], "dense_trial.py", k, mode),
        tuple(deps),
    )


def early():
    for k in ORDER:
        yield job(k, "direct")
    yield job(d.ORIGINAL, "reserve")
    for k in ORDER:
        yield job(k, "tools")
    for k in ORDER[1:4]:
        yield job(k, "reserve")
    for k in ORDER:
        yield job(k, "year")


def later():
    for k in ORDER[4:]:
        yield job(k, "reserve")
    for k in PANELS["ordinary"]:
        yield job(k, "ordinary")
    for k in PANELS["resident"]:
        yield job(k, "resident")


if __name__ == "__main__":
    run(*sys.argv[1:])
