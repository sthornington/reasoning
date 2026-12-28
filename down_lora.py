"""Fit low-rank updates to a fixed block of input columns in each down projection."""

import math
import random
import re
from contextlib import contextmanager

import card_practice
import function_order as fo
import logic_state as s
import lookup_trial as lookup
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

x, base, e = fo.x, fo.base, s.e
ROOT = s.ROOT / "down"
SEED = 918324
RANK = 8
ALPHA = 16
RATE = 0.0007
ARMS = {
    "rule": "Rule block",
    "random": "Random block",
    "copy": "Rule block, copy control",
}
HIDDEN = x.b.f.HIDDEN


def folder(key):
    if key not in ARMS:
        raise ValueError("Unknown treatment")
    return ROOT / key


def path(key):
    return folder(key) / "down.gguf"


def trained(key):
    return folder(key) / "verified.json"


def tested(key):
    return folder(key) / "trials.json"


def lessons(copy=False):
    qs = s.g.panel("fit")
    rr = s.strong.responses("fit")
    if digest(rr) != read(s.strong.DONE)["fit"]:
        raise ValueError("Changed teacher")
    groups = []

    def row(prompt, answer, supply=False):
        system, user = prompt
        if copy and supply:
            user += "\nCopy this checked answer exactly. " + answer
        return {"system": system, "user": user, "gold": answer}

    for q, r in zip(qs, rr, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Unaligned supervision")
        if not r["finished"] or q.gold != r["answer"]:
            continue
        bits = s.truth(q)
        rows = [
            row(s.judge(q, c), b, True) for c, b in zip(q.choices, bits, strict=True)
        ]
        groups.append(
            [
                row((s.g.DIRECT, q.prompt), r["answer"]),
                *rows,
                row(s.count(bits), "".join(map(str, q.counts)), True),
                row(s.choose(q, q.counts), r["answer"]),
            ]
        )
    if len(groups) != 98:
        raise ValueError("Unexpected training set")
    return groups


def schedule(copy):
    groups = lessons(copy)
    rng = random.Random(SEED)
    rng.shuffle(groups)
    rules, tools, decoys = card_practice.curriculum()
    rule_ids = rng.sample(range(len(rules)), len(groups) // 2)
    tool_ids = rng.sample(range(len(tools)), len(groups) // 2)
    return [
        groups[2 * i] + groups[2 * i + 1] + [rules[a], tools[b], decoys[b]]
        for i, (a, b) in enumerate(zip(rule_ids, tool_ids, strict=True))
    ]


def selection(key):
    folder(key)
    order = fo.checked()["order"]
    return fo.selections(order)["rule" if key == "copy" else key]


def spec(key):
    return {
        "version": 1,
        "seed": SEED,
        "rate": RATE,
        "rank": RANK,
        "alpha": ALPHA,
        "parent": x.checked(fo.SOURCE)["sha256"],
        "key": key,
        "channels": digest(selection(key)),
        "inputs": digest(schedule(key == "copy")),
        "teacher": read(s.strong.DONE)["fit"],
    }


def init(ids, device, *, hidden=HIDDEN):
    import torch

    params = []
    for indices in ids:
        a = torch.empty((RANK, len(indices)), device=device)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.zeros((hidden, RANK), device=device)
        params.append((torch.nn.Parameter(a), torch.nn.Parameter(b)))
    return params


def adapter(value, a, b, indices=None):
    import torch.nn.functional as F

    if indices is not None:
        value = value.index_select(-1, indices)
    return (ALPHA / RANK) * F.linear(F.linear(value, a.to(value)), b.to(value))


@contextmanager
def install(engine, params, ids=None):
    handles = []

    def attach(a, b, indices):
        def hook(module, args, out):
            return out + adapter(args[0], a, b, indices)

        return hook

    try:
        for i, (layer, (a, b)) in enumerate(
            zip(base.core.layers_of(engine), params, strict=True)
        ):
            hook = attach(a, b, None if ids is None else ids[i])
            handles.append(layer.mlp.down_proj.register_forward_hook(hook))
        yield
    finally:
        for h in handles:
            h.remove()


def fit(engine, ids, inputs):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    params = init(ids, "cuda")
    flat = [p for pair in params for p in pair]
    opt = torch.optim.AdamW(
        flat, lr=RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    losses = []
    with torch.enable_grad(), install(engine, params, ids):
        for j, example in enumerate(inputs, 1):
            opt.param_groups[0]["lr"] = (
                RATE
                * min(j / 5, 1)
                * (0.55 + 0.45 * math.cos(math.pi * j / len(inputs)))
            )
            batch = x.n.transfer.batch(
                [x.n.transfer.encode(engine.tok, v) for v in example],
                engine.tok.pad_token_id,
                "cuda",
            )
            opt.zero_grad(set_to_none=True)
            logits, labels = x.n.forward(engine, batch)
            each = F.cross_entropy(logits, labels, reduction="none")
            idx = batch[1][0]
            per = torch.zeros(len(example), device=idx.device).scatter_add_(
                0, idx, each
            ) / torch.bincount(idx, minlength=len(example))
            groups = per[:14].view(2, 7)
            terms = torch.stack(
                [
                    groups[:, 0].mean(),
                    groups[:, 1:5].mean(),
                    groups[:, 5].mean(),
                    groups[:, 6].mean(),
                    per[14:].mean(),
                ]
            )
            loss = terms.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flat, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(terms.detach().tolist())
            if j % 7 == 0:
                print("Step", j, round(float(loss.detach()), 4), flush=True)
    return params, losses


def padded(params, ids, width):
    import torch

    full = []
    for (a, b), idx in zip(params, ids, strict=True):
        if (
            len(idx) != a.shape[1]
            or len(idx.unique()) != len(idx)
            or int(idx.min()) < 0
            or int(idx.max()) >= width
        ):
            raise ValueError("Invalid placement")
        wide = torch.zeros((a.shape[0], width), device=a.device)
        wide[:, idx] = a.float()
        full.append((wide.half(), b.half()))
    return full


def export(g, dest, factors, *, layers=None, alpha=ALPHA):
    import numpy as np
    import torch

    ids = list(range(len(factors))) if layers is None else list(layers)
    if (
        not ids
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= fo.N
        or len(ids) != len(factors)
    ):
        raise ValueError("Invalid LoRA layer order")
    tmp = dest.with_suffix(".partial")
    writer = g.GGUFWriter(str(tmp), "mistral3")
    writer.add_type(g.GGUFType.ADAPTER)
    writer.add_string(g.Keys.Adapter.TYPE, "lora")
    writer.add_float32(g.Keys.Adapter.LORA_ALPHA, float(alpha))
    matrices = {}
    for i, (a, b) in zip(ids, factors, strict=True):
        prefix = x.b.f.o.names(i)[2]
        for end, v in ((".lora_a", a), (".lora_b", b)):
            array = v.detach().cpu().contiguous().numpy()
            if (
                array.dtype != np.float16
                or not np.isfinite(array).all()
                or not np.any(array)
            ):
                raise ValueError("Missing or nonfinite factors")
            matrices[prefix + end] = array
            writer.add_tensor(prefix + end, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    fresh = g.GGUFReader(str(tmp))
    if float(fresh.fields[g.Keys.Adapter.LORA_ALPHA].contents()) != float(alpha):
        raise ValueError("Adapter scale changed on reload")
    book = {t.name: t.data for t in fresh.tensors}
    if book.keys() != matrices.keys() or any(
        book[k].tobytes() != v.tobytes() for k, v in matrices.items()
    ):
        raise ValueError("LoRA tensor mismatch")
    loaded = [
        tuple(
            torch.from_numpy(book[x.b.f.o.names(i)[2] + ext].copy()).to(a.device)
            for ext in (".lora_a", ".lora_b")
        )
        for i, (a, b) in zip(ids, factors, strict=True)
    ]
    tmp.replace(dest)
    return loaded


def train(key):
    import torch

    cfg = spec(key)
    folder(key).mkdir(parents=True, exist_ok=True)
    with fo.deployed() as (engine, g, panels, raw):
        ids = torch.tensor(selection(key), device="cuda")
        params, losses = fit(engine, ids, schedule(key == "copy"))
        base.check_equal(raw, base.logits(engine, panels))
        factors = padded(params, ids, fo.WIDTH)
        with install(engine, factors):
            active = base.logits(engine, panels)
        base.check_equal(raw, base.logits(engine, panels))
        restored = export(g, path(key), factors)
        with install(engine, restored):
            deployed = base.logits(engine, panels)
            base.check_equal(active, deployed)
            guards = base.measurements(deployed, panels)
        if base.compare(deployed, raw)["exact"]:
            raise ValueError("Inactive update")
    result = {
        "sha256": checksum(path(key)),
        "bytes": path(key).stat().st_size,
        "guards": guards,
        "losses": losses,
    }
    write(trained(key), {"spec": cfg, "data": result, "digest": digest(result)})
    checked(key)


def checked(key):
    rec = read(trained(key))
    data = rec["data"]
    if (
        rec["spec"] != spec(key)
        or digest(data) != rec["digest"]
        or checksum(path(key)) != data["sha256"]
        or data["bytes"] != path(key).stat().st_size
        or len(data["losses"]) != 49
        or any(
            len(t) != 5 or not all(0 <= s < math.inf for s in t) for t in data["losses"]
        )
    ):
        raise ValueError("Unverified LoRA training")
    return data


def protocol(key):
    import held_rules as rules

    return {
        "adapter": checked(key)["sha256"],
        "logic": s.spec(fo.SOURCE),
        "rules": rules.config(fo.SOURCE, s.MODE),
        "tools": lookup.spec(fo.SOURCE, s.MODE),
    }


def validate(key):
    import held_rules as rules

    rec = read(tested(key))
    data = rec["data"]
    if (
        rec["config"] != protocol(key)
        or rec["digest"] != digest(data)
        or set(data["buffers"]) != {"KV", "model", "compute"}
        or not 0 < data["seconds"] < 1e6
    ):
        raise ValueError("Trial mismatch")
    return (
        s.replay(data["logic"]),
        rules.score(data["rules"], s.MODE),
        lookup.score(data["tools"], read(x.h.SNAPSHOT), s.MODE),
    )


async def evaluate(key):
    from pathlib import Path

    import held_rules as rules

    cfg = protocol(key)
    file = x.path(fo.SOURCE)
    if checksum(file) != cfg["logic"]["model"]:
        raise ValueError("Wrong base")
    log = folder(key) / "runtime.log"
    with (
        log.open("w") as out,
        e.server(
            file,
            str(e.BINS / "llama-server"),
            slots=e.pr.BATCH,
            log=out,
            show_buffers=True,
            context_per_slot=e.pr.CONTEXT,
            adapter=path(key),
        ) as client,
    ):
        e.pr.check_template(client)
        live = client.request("/lora-adapters")
        if (
            len(live) != 1
            or live[0]["scale"] != 1
            or not Path(live[0]["path"]).samefile(path(key))
        ):
            raise ValueError("Runtime adapter inactive")
        engine = e.Student(client, s.MODE, e.pr.BATCH)
        data = {
            "logic": await s.evaluate(engine, s.MODE),
            "rules": await rules.evaluate(engine, s.MODE),
            "tools": await lookup.evaluate(engine, s.MODE),
            "seconds": sum(x[-1] for x in engine.engine.calls),
        }
    data["buffers"] = e.buffers(log.read_text(errors="replace"))
    if checksum(file) != cfg["logic"]["model"] or protocol(key) != cfg:
        raise ValueError("Changed deployment")
    write(tested(key), {"config": cfg, "data": data, "digest": digest(data)})
    summary, _, _ = validate(key)
    print(key, summary["rows"], summary["verified"]["right"], flush=True)


def jobs():
    import held_rules as rules
    from campaign import Work

    for k in ARMS:
        yield Work(
            "down-fit-" + k,
            trained(k),
            ("./torch-run", "down_lora.py", k, "fit"),
            (fo.DONE, s.strong.DONE),
        )
        yield Work(
            "down-test-" + k,
            tested(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "down_lora.py",
                k,
                "test",
            ),
            (
                trained(k),
                s.marker(fo.SOURCE),
                lookup.marker(fo.SOURCE, s.MODE),
                rules.marker(fo.SOURCE, s.MODE),
            ),
        )


def tools_won(data):
    return {(role, *v) for role in x.CONDITIONS for v in data[role]["wins"]}


def allocated(key, resources):
    runtime = folder(key) / "runtime.log"
    if not runtime.exists():
        return "–", "–"
    log = runtime.read_text(errors="replace")
    mb = re.findall(r"CUDA0\s+LoRA buffer size\s*=\s*([0-9.]+) MiB", log)
    if len(mb) != 1 or e.buffers(log) != resources or not 0 < float(mb[0]) < 100:
        raise ValueError("Unverified GPU allocation")
    return mb[0], f"{sum(resources.values()) + float(mb[0]):,.2f}"


def report():
    import held_rules as rules
    from followups import row

    if not any(trained(k).exists() for k in ARMS):
        return []
    ref = (
        s.checked(fo.SOURCE),
        rules.checked(fo.SOURCE, s.MODE),
        lookup.checked(fo.SOURCE, s.MODE),
    )
    teacher = (
        s.checked("teacher"),
        rules.checked("teacher", s.MODE),
        lookup.checked("teacher", s.MODE),
    )
    results = {"No adapter": ref, "120B short": teacher}
    sizes = []
    for k, name in ARMS.items():
        if trained(k).exists():
            rec = checked(k)
            time = adapter_mb = total_mb = "–"
            if tested(k).exists():
                results[name] = validate(k)
                adapter_mb, total_mb = allocated(k, read(tested(k))["data"]["buffers"])
                time = f"{read(tested(k))['data']['seconds']:.2f}"
            sizes.append(row(name, f"{rec['bytes']:,}", adapter_mb, total_mb, time))
    trials = []
    decisions = []
    costs = []
    for name, (logic, rule, tool) in results.items():
        won = tools_won(tool)
        direct = logic["direct"]
        decisions.append(
            row(
                name,
                direct["right"],
                direct["flip"],
                direct["stable"],
                len(direct["both"]),
                logic["fixed"],
            )
        )
        trials.append(
            row(
                name,
                logic["direct"]["right"],
                logic["rows"],
                logic["valid"],
                logic["tables"],
                logic["sum_control"],
                logic["staged"]["right"],
                logic["verified"]["right"],
                len(logic["verified"]["both"]),
            )
        )
        costs.append(
            row(
                name,
                rule[0],
                len(rule[2]),
                len(ref[1][2] - rule[2]),
                len(rule[2] - ref[1][2]),
                len(won),
                len(tools_won(ref[2]) - won),
                len(won - tools_won(ref[2])),
                len(tools_won(teacher[2]) - won),
                len(tool["reading"]["wins"]),
            )
        )
    return [
        "## Can a rank-eight down-projection update teach deduction?",
        "",
        "The [controlled LoRA test](ACTIVATIONS.md#can-a-small-down-projection-adapter-teach-a-checked-deduction) uses the same 98 verified final answers from the 120B teacher and intermediate targets derived by a deterministic checker. The copy control sees the digit targets in its training prompts. It receives the same unaided tests as the other arms. A valid table has four readable rows. Count tests correct rows supplied by the evaluator. Verified requires every intermediate step and the final choice to be right. Groups require four verified deductions. With longer deliberation on the original puzzles the teacher got 67 of 96 answers and 13 of 24 groups.",
        "",
        "The next table concerns direct answers alone. Flip requires both answers when the intervention changes the solution, Stable requires both when it leaves the solution unchanged and All requires both pairs together. Fixed counts groups that received the same legal letter four times even though three different letters are required.",
        "",
        "| Model | Direct /96 | Flip /24 | Stable /24 | All /24 | Fixed /24 |",
        "|---|---:|---:|---:|---:|---:|",
        *decisions,
        "",
        "| Model | Direct /96 | Rows /384 | Valid /96 | Tables /96 | Count /96 | Staged /96 | Verified /96 | Groups /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *trials,
        "",
        "Each full rule map requires 18 correct answers. Lookups require the exact calls, arguments, conclusion and citations. Lost and Added compare individual maps and tool trials with the unchanged base. Teacher lost compares lookup successes with the short-answer teacher. Reading provides both pieces of evidence.",
        "",
        "| Model | Rules /288 | Maps /16 | Lost | Added | Lookups /72 | Lost | Added | Teacher lost | Reading /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "Each fit trains 692,224 parameters across 26 layers. The runtime adapter stores 1,384,448 half-precision values including zero padding, in addition to the 1,254,497,184-byte base file. GPU buffers include model, adapter, KV cache and compute allocations. Seconds include batched generation for all three tests and supplied-state controls. Missing timing means the deployment test has yet to finish.",
        "",
        "| Adapter | Added bytes | Adapter MiB | GPU buffers MiB | Seconds |",
        "|---|---:|---:|---:|---:|",
        *sizes,
        "",
    ]


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=ARMS)
    parser.add_argument("stage", choices=("fit", "test"))
    args = parser.parse_args()
    if args.stage == "fit":
        train(args.key)
    else:
        asyncio.run(evaluate(args.key))
