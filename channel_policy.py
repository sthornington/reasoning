"""Transfer verified teacher tool updates between different physical channel layouts."""

import math
from contextlib import ExitStack

import restore_web as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, x, d = w.t, w.x, w.d
BASE = w.FILES[-1]
SOURCE = "lift-mapped"
ROOT = t.ROOT / "policy-transfer"
DONE = ROOT / "complete.json"
FILES = {
    "policy-shared": "Shared channels",
    "policy-mapped": "Reconstructed channels",
    "policy-shuffle": "Shuffled reconstruction",
    "policy-four": "Four database layers",
    "policy-quiet": "Four quiet controls",
}
ALL = tuple(FILES)[:3]
FACT = (19267, 6507)
TOKENS = (
    "a4445eaf1e52ab55b26ef13b0f38a8f4cced339dfa733243e1379327ef5c22dc",
    "4bcacf998f3210540f3e04ce1f7e47a14a417b3f5a7a20e1d49281da2b58b68b",
)
SEED = 830924


def path(k):
    if k not in FILES:
        raise ValueError("Unknown policy")
    return ROOT / (k + ".gguf")


def config():
    import down_lora as dl
    import lift_intact as lift

    base = w.checked(BASE)
    if lift.config()["model"] != base["parent"] or base["indices"] != digest(
        d.checked(w.FIT)["indices"]
    ):
        raise ValueError("Different parent or retained columns")
    return {
        **t.spec(24),
        "policy": 1,
        "recipient": base["sha256"],
        "adapter": lift.checked()[SOURCE]["sha256"],
        "indices": base["indices"],
        "rank": dl.RANK,
        "alpha": dl.ALPHA,
        "panels": list(TOKENS),
        "commands": list(FACT),
        "ridge": d.r.RIDGE,
        "shuffle": SEED,
        "positions": 136 * d.r.pg.SAMPLES,
        "premises": x.PANELS["repeat"][2],
    }


def questions():
    import gate_trial as g
    import state_protect as p

    train = []
    for rows in p.lessons()[:6]:
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            if {a["gold"].split()[0], b["gold"].split()[0]} != {"FACT", "WEB"}:
                raise ValueError("Unpaired teacher commands")
            train.extend(
                (q["system"], q["user"])
                for q in sorted([a, b], key=lambda v: v["gold"])
            )
    cat = read(g.h.x.h.SNAPSHOT)
    cases = sorted(
        (q for q in g.panel() if q["condition"] in ("neither", "card")),
        key=lambda q: (q["name"], q["above"], q["condition"] == "card"),
    )
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        if (
            a["q"] != b["q"]
            or a["name"] in a["others"]
            or b["name"] not in b["others"]
            or sum(x != y for x, y in zip(a["others"], b["others"], strict=True)) != 1
        ):
            raise ValueError("Wrong counterfactual")
    repeat = [g.render(q, [], cat) for q in cases]
    if len(set(train + repeat)) != 96 or len(train) != 48 or len(repeat) != 48:
        raise ValueError("Overlapping evidence")
    return train, repeat


def batches(tok, device):
    import torch

    import portable_reasoning as pr

    if [tok.decode([i]) for i in FACT] != [" FA", "FA"]:
        raise ValueError("Unexpected database tokens")
    for ps, signature in zip(questions(), TOKENS, strict=True):
        seq = pr.tokenize(tok, ps)["direct"]
        if digest(seq) != signature:
            raise ValueError("Changed policy prompts")
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v, device=device) for v in seq],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        yield (
            ids,
            (
                torch.arange(len(seq), device=device),
                ids.new_tensor([len(v) - 1 for v in seq]),
            ),
        )


def transfer(samples, a, keep, seed):
    import torch

    if (
        samples.ndim != 2
        or samples.size(1) != a.size(1)
        or not torch.equal(keep, keep.unique(sorted=True))
    ):
        raise ValueError("Invalid adapter basis")
    shared = a.index_select(1, keep)
    fitted = d.r.fit(
        samples.index_select(1, keep), shared, samples.float() @ a.float().T
    ).to(a.dtype)
    order = torch.randperm(len(keep), generator=torch.Generator().manual_seed(seed))
    return shared, fitted, fitted.index_select(1, order.to(a.device))


def fit(engine, gg, cfg, premise):
    import torch

    import lift_intact as lift

    factors = lift.bridge.load_adapter(
        gg, lift.path(SOURCE), cfg["adapter"], lift.WIDTH, "cuda"
    )
    ids, points = t.calibration(engine.tok, "cuda")
    pos = d.r.pg.sample_points(points[1][-len(ids) :])
    train = d.r.pg.capture(engine, ids, pos)
    hold = d.r.pg.capture(engine, *premise)
    arms = {k: [] for k in ALL}
    stats = []
    for i, ((a, b), samples, check, columns) in enumerate(
        zip(factors, train, hold, d.checked(w.FIT)["indices"], strict=True)
    ):
        if (
            samples.shape != (cfg["positions"], lift.WIDTH)
            or len(columns) != cfg["width"]
        ):
            raise ValueError("Unexpected calibration dimensions")
        keep = torch.tensor(columns, device=a.device)
        donors = lift.indices(i)
        shared = int(torch.isin(keep.cpu(), donors).sum())
        if not torch.equal(a.count_nonzero(0).cpu().nonzero().flatten(), donors):
            raise ValueError("Unexpected support in donor")
        candidates = transfer(samples, a, keep, SEED + i)
        target = check.float() @ a.float().T
        row = {"shared": shared, "energy": float(target.square().sum())}
        for k, u in zip(ALL, candidates, strict=True):
            arms[k].append((u, b))
            row[k] = float(
                (target - check.index_select(1, keep).float() @ u.float().T)
                .square()
                .sum()
            )
        stats.append(row)
    return arms, stats


def condition(pair, pos=None):
    import down_lora as dl

    def hook(module, args, out):
        delta = dl.adapter(args[0], *pair)
        if pos is None:
            return out + delta
        result = out.clone()
        result[pos] = out[pos] + delta[pos]
        return result

    return hook


def measure(logits):
    return w.measure(logits, web=FACT)


def assignments(first):
    chosen, quiet = w.select(first)
    return {
        **{key: list(range(t.b.f.N)) for key in ALL},
        "policy-four": chosen,
        "policy-quiet": quiet,
    }


def experiment(engine, gg, cfg):
    import torch

    import down_lora as dl

    train, repeat = batches(engine.tok, "cuda")
    premise = x.panels(engine.tok, "cuda")["repeat"]
    body = t.core.backbone_of(engine)
    intact = x.forward(body, premise)
    reference = x.differences(intact)
    arms, stats = fit(engine, gg, cfg, premise)
    mapped = arms["policy-mapped"]
    files = {}

    def observe():
        return x.forward(body, repeat), x.forward(body, premise)

    def verify(a, b):
        if any(not torch.equal(u, v) for u, v in zip(a, b, strict=True)):
            raise ValueError("Policy reload or rollback failed")

    with t.rollback(engine):
        for layer, weights in zip(body.layers, w.matrices(gg, BASE), strict=True):
            t.core.assign(layer, weights)
        before = observe()
        if x.losses(before[1], reference) != w.checked(BASE)["losses"]:
            raise ValueError("Changed recipient")
        options = {"readout": measure, "intervention": condition}
        first = w.scan(
            engine, train, mapped, list(range(t.b.f.N)), last=False, **options
        )
        sites = sorted(i for row in w.select(first) for i in row)
        second = w.scan(engine, repeat, mapped, sites, last=True, **options)
        for k, indices in assignments(first).items():
            pairs = [arms.get(k, mapped)[i] for i in indices]

            def applied(factors, sites=indices):
                with ExitStack() as stack:
                    for i, pair in zip(sites, factors, strict=True):
                        handle = body.layers[i].mlp.down_proj.register_forward_hook(
                            condition(pair)
                        )
                        stack.callback(handle.remove)
                    return observe()

            expected = applied(pairs)
            loaded = dl.export(gg, path(k), pairs, layers=indices)
            replay = applied(loaded)
            verify(expected, replay)
            verify(before, observe())
            files[k] = {
                "layers": indices,
                "test": measure(engine.model.lm_head(replay[0])),
                "losses": x.losses(replay[1], reference),
                "sha256": checksum(path(k)),
                "bytes": path(k).stat().st_size,
                "adapter_parameters": sum(a.numel() + b.numel() for a, b in loaded),
            }
            print("Checked", k, indices, flush=True)
    if not torch.equal(intact, x.forward(body, premise)):
        raise ValueError("Parent changed")
    return {
        "discover": first,
        "repeat": second,
        "files": files,
        "energy": reference.square().sum(1).tolist(),
        "stats": stats,
    }


def validate(cfg, data):
    first, second = data["discover"], data["repeat"]
    planned = assignments(first)
    for panel, indices, fields in [
        (first, planned[ALL[0]], {"all"}),
        (second, planned["policy-four"] + planned["policy-quiet"], {"all", "last"}),
    ]:
        if set(panel["layers"]) != set(map(str, indices)):
            raise ValueError("Different policy sites")
        w.validate_measure(panel["base"])
        for v in panel["layers"].values():
            if set(v) != fields:
                raise ValueError("Missing controls")
            for result in v.values():
                w.validate_measure(result)
    if data["energy"] != d.checked(w.FIT)["energy"] or len(data["stats"]) != t.b.f.N:
        raise ValueError("Missing controls")
    for row in data["stats"]:
        if (
            not 0 < row["shared"] <= cfg["width"]
            or not 0 < row["energy"] < math.inf
            or any(not 0 <= row[k] < math.inf for k in ALL)
        ):
            raise ValueError("Invalid residual")
    files = data["files"]
    if files.keys() != FILES.keys() or len(
        {f["sha256"] for f in files.values()}
    ) != len(FILES):
        raise ValueError("Changed arms")
    for k, v in files.items():
        w.validate_measure(v["test"])
        x.error(data, v["losses"])
        count = len(planned[k]) * cfg["rank"] * (cfg["width"] + t.b.f.HIDDEN)
        if (
            v["layers"] != planned[k]
            or v["adapter_parameters"] != count
            or v["bytes"] != path(k).stat().st_size
            or v["bytes"] < count * 2
            or checksum(path(k)) != v["sha256"]
        ):
            raise ValueError("Incorrect policy export")


def verified():
    return w.verified(marker=DONE, spec=config, check=validate)


def checked(k):
    path(k)
    cfg, data = verified()
    return {**cfg, **data["files"][k]}


def job():
    import lift_intact as lift
    from campaign import Work

    return Work(
        "channel-policy-transfer",
        DONE,
        ("./torch-run", "channel_policy.py"),
        (w.DONE, lift.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()

    def check_sources():
        if (
            checksum(t.path(BASE)) != cfg["recipient"]
            or checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
        ):
            raise ValueError("Source changed")

    check_sources()
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg)
    check_sources()
    if config() != cfg:
        raise ValueError("Policy changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    verified()


if __name__ == "__main__":
    run()
