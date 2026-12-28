"""Test request-local LoRA activation with a single dense model and resident adapter."""

import argparse
import asyncio
import math
from contextlib import contextmanager

import gate_trial as g
import mac_core
import work_repeat as w
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

live, f = w.live, w.z.order
ROOT = f.ROOT / "contract"
TOOLS = frozenset(("peak_event", "gate_card"))
PROMPTS = (
    "List two colors.",
    "What is 3 plus 5?",
    "Which is heavier, a pound or an ounce?",
    "What follows Monday?",
)


class AdapterRequests:
    """Require per-request confirmation without mutating the shared server."""

    def __init__(self, client, active):
        if type(active) is not bool:
            raise ValueError("Expected binary adapter state")
        self.client = client
        self.scale = float(active)
        self.count = 0

    def tokens(self, system, question):
        return self.client.tokens(system, question)

    def request(self, path, body, timeout=120):
        if path in ("/tokenize", "/detokenize"):
            return self.client.request(path, body, timeout=timeout)
        if path != "/completion" or "lora" in body or body.get("stream"):
            raise ValueError("Unexpected request or scale override")
        settings = [{"id": 0, "scale": self.scale}]
        result = self.client.request(path, {**body, "lora": settings}, timeout=timeout)
        batch = result if isinstance(result, list) else [result]
        if not batch or any(
            r.get("generation_settings", {}).get("lora") != settings for r in batch
        ):
            raise ValueError("Server did not confirm adapter scale")
        self.count += len(batch)
        return result


class Session(AdapterRequests):
    """Only the tools offered by the host determine the per-request adapter scale."""

    def __init__(self, client, tools):
        tools = frozenset(tools)
        if tools and tools != TOOLS:
            raise ValueError("Unknown tool contract")
        super().__init__(client, bool(tools))


def marker(kind, mode):
    if kind not in f.MODELS or mode not in ("cpu", "gpu"):
        raise ValueError("Unknown contract test")
    return ROOT / kind / (mode + ".json")


def key(kind):
    return next(k for k in f.PRIMARY if f.family(k) == kind)


def config(kind):
    k = key(kind)
    plan = w.spec(k)
    return {
        "version": 2,
        "role": k,
        "tools": sorted(TOOLS),
        "model": plan["model"],
        "adapter": plan["adapter"],
        "prompts": digest(PROMPTS),
        "server": live.checksum(live.BINS / "llama-server"),
        "bytes": w.z.adapter_base(k).stat().st_size
        + w.z.adapter_info(k)[0].stat().st_size,
        "parameters": f.l.config()["base_parameters"]
        - (f.l.cut.SAVED if kind == "cut" else 0)
        + 26 * (f.config(kind)["width"] + f.s.d.HIDDEN) * f.s.d.RANK,
    }


def probe(client, prompt, cache):
    ids = client.tokens("You are a local assistant.", prompt)
    result = client.request(
        "/completion",
        {
            "prompt": ids,
            "temperature": 0,
            "n_predict": 1,
            "n_probs": 5,
            "cache_prompt": cache,
            "return_tokens": True,
        },
    )
    scores = [
        (x["id"], x["logprob"])
        for x in result["completion_probabilities"][0]["top_logprobs"]
    ]
    if len(scores) != 5 or any(not math.isfinite(v) for _, v in scores):
        raise ValueError("Missing finite token scores")
    return scores


def cpu(kind):
    cfg = config(kind)
    file = marker(kind, "cpu")
    file.parent.mkdir(parents=True, exist_ok=True)
    k = key(kind)
    model, adapter = w.z.adapter_base(k), w.z.adapter_info(k)[0]

    def verify():
        if (
            live.checksum(model) != cfg["model"]
            or live.checksum(adapter) != cfg["adapter"]
        ):
            raise ValueError("Wrong checkpoint")

    verify()
    with file.with_suffix(".log").open("w") as log:

        def serve(path):
            return mac_core.server(
                model,
                str(live.BINS / "llama-server"),
                adapter=path,
                log=log,
                cpu_threads=3,
            )

        data = {}
        for cache in (True, False):
            with serve(None) as base:
                standalone = [probe(base, p, cache) for p in PROMPTS]
            results = []
            with serve(adapter) as client:
                mac_core.verify_adapter(client, adapter)
                plain, tools = Session(client, ()), Session(client, TOOLS)
                for p, reference in zip(PROMPTS, standalone, strict=True):
                    default, off, on, back, again = [
                        probe(c, p, cache) for c in (client, plain, tools, plain, tools)
                    ]
                    results.append(
                        [
                            reference == off,
                            default == on,
                            off == back,
                            on == again,
                            off != on,
                            default[0][0] == on[0][0],
                            abs(default[0][1] - on[0][1]),
                        ]
                    )
                mac_core.verify_adapter(client, adapter)
            data["reuse" if cache else "fresh"] = results
    verify()
    if cfg != config(kind):
        raise ValueError("Changed inputs")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    print(kind, cpu_checked(kind), flush=True)


def cpu_checked(kind):
    record = read(marker(kind, "cpu"))
    data = record["data"]
    if (
        record["config"] != config(kind)
        or record["digest"] != digest(data)
        or set(data) != {"reuse", "fresh"}
    ):
        raise ValueError("Invalid CPU verification")
    out = {}
    for mode, rows in data.items():
        if len(rows) != len(PROMPTS) or any(
            len(r) != 7
            or any(type(x) is not bool for x in r[:-1])
            or not 0 <= r[-1] < 1000
            for r in rows
        ):
            raise ValueError("Invalid CPU measurements")
        out[mode] = [
            *(sum(col) for col in list(zip(*rows, strict=True))[:-1]),
            max(r[-1] for r in rows),
        ]
    return out


def gpu_config(kind):
    k = key(kind)
    plan, tools = w.spec(k), g.spec(k, "direct")
    cfg = config(kind)
    if any(plan[i] != tools[i] or plan[i] != cfg[i] for i in ("model", "adapter")):
        raise ValueError("Different tool and reasoning weights")
    return {"runtime": cfg, "plan": plan, "tools": tools}


def catalog(client):
    active = Session(client, TOOLS)
    engine = g.e.Student(active, "direct", slots=live.BATCH)
    rows = asyncio.run(g.evaluate(engine, "direct"))
    g.score(rows, "direct")
    return {"rows": rows, "calls": engine.engine.calls, "replies": active.count}


def gpu(kind):
    file = marker(kind, "gpu")
    file.parent.mkdir(parents=True, exist_ok=True)
    k = key(kind)
    cfg = gpu_config(kind)
    data = {}

    @contextmanager
    def crossover(client):
        data["first"] = catalog(client)
        plain = Session(client, ())
        yield plain
        data["plain"] = plain.count
        data["last"] = catalog(client)

    stage = file.with_name("interleaved.json")
    live.run_plan(
        stage,
        cfg["plan"],
        model_path=w.z.adapter_base(k),
        adapter=w.z.adapter_info(k)[0],
        panel_inputs=(*w.panel(), w.cached()),
        profile=crossover,
    )
    data["reason"] = read(stage)
    validate(data, cfg)
    if cfg != gpu_config(kind):
        raise ValueError("Changed contract conditions")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    print(kind, "verified", data["plain"], flush=True)


def validate(data, cfg):
    summary = w.summary(data["reason"], cfg["plan"])
    total = sum(len(replies) for _, replies in data["reason"]["calls"])
    if not total <= data["plain"] <= total * 2 or set(data["reason"]["buffers"]) != {
        "model",
        "KV",
        "compute",
        "adapter",
    }:
        raise ValueError("Missing completion or memory record")
    results = {}
    for name in ("first", "last"):
        run = data[name]
        calls = run["calls"]
        if (
            sum(len(r["actions"]) for r in run["rows"]) != run["replies"]
            or sum(n for n, _, _ in calls) != run["replies"]
            or any(
                not 0 < sec < 1e4
                or not 1 <= n <= live.BATCH
                or not n <= tokens <= n * 24
                for n, tokens, sec in calls
            )
        ):
            raise ValueError("Incomplete tool pass")
        results[name] = (g.score(run["rows"], "direct"), sum(s for _, _, s in calls))
    return summary, results


def checked(kind):
    doc = read(marker(kind, "gpu"))
    if doc["config"] != gpu_config(kind) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed crossover")
    return validate(doc["data"], doc["config"])


def jobs(kind):
    from campaign import Work

    k = key(kind)
    cmd = (
        "flock",
        ".local/gpu.lock",
        ".local/research-tools/bin/python",
        "-u",
        "memory_watch.py",
        "contract_trial.py",
        kind,
    )
    yield Work(
        "contract-cpu-" + kind, marker(kind, "cpu"), (*cmd, "cpu"), (w.z.marker(k),)
    )
    yield Work(
        "contract-gpu-" + kind,
        marker(kind, "gpu"),
        (*cmd, "gpu"),
        (
            marker(kind, "cpu"),
            w.marker(k),
            w.marker(f.MODELS[kind]),
            w.marker("teacher"),
            g.marker(k, "direct"),
            g.marker("teacher", "direct"),
        ),
    )


def report():
    probes = {
        kind: cpu_checked(kind) for kind in f.MODELS if marker(kind, "cpu").is_file()
    }
    if not probes:
        return []
    lines = [
        "### Can one resident adapter switch between tools and unaided reasoning?",
        "",
        "The host [checks the offered tools](ACTIVATIONS.md#can-the-host-switch-a-single-resident-adapter) before each request. It sees no answer keys. The tool adapter stays active even when all records are already present. This deployment control cannot protect unaided reasoning when applications always expose the tools.",
        "",
        "On four short CPU probes, compare all five leading token IDs and log probabilities for exact equality. Off and on use separate reference calls to the base model alone and to the default loaded adapter. Repeat each scale after switching away. Changed counts probes where the scales differ. Top compares the leading token with the default adapter. The last column measures the largest absolute change in that leading log probability.",
        "",
        "| Width | Prompt cache | Off /4 | On /4 | Repeat off /4 | Repeat on /4 | Changed /4 | Top /4 | Max change |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, record in probes.items():
        for mode, values in record.items():
            lines.append(row(kind.title(), mode, *values[:-1], f"{values[-1]:.5f}"))
    lines.append("")
    records = {kind: checked(kind) for kind in probes if marker(kind, "gpu").is_file()}
    if not records:
        return lines
    teacher, strict = w.checked("teacher"), g.checked("teacher", "direct")[0]
    lines.extend(
        [
            "On the GB10 we replay the same tool panel before and after the reasoning questions and games in one server process with prompt caching. Reasoning allows 768 tokens. Tools allow 24 per turn. The teacher reference here uses that same short tool policy. Its deliberating tool performance is much higher. Lost counts successes by this teacher that the deployment missed.",
            "",
            "| Mode | Pairs /56 | Lost | Games /12 | Lost | Tools /120 | Lost | Reading /24 | Lost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    def line(label, reason, tools):
        vals = []
        for k in ("pairs", "wins", "minimal", "reading"):
            ref, result = (
                (teacher, reason) if k in ("pairs", "wins") else (strict, tools)
            )
            vals.extend([len(result[k]), len(ref[k] - result[k])])
        return row(label, *vals)

    lines.append(line("Teacher", teacher, strict))
    costs = []
    for kind, (reason, tools) in records.items():
        cfg = config(kind)
        base, k = f.MODELS[kind], key(kind)
        ref = w.checked(base)
        lines.append(
            row(
                kind.title() + " without adapter",
                len(ref["pairs"]),
                len(teacher["pairs"] - ref["pairs"]),
                len(ref["wins"]),
                len(teacher["wins"] - ref["wins"]),
                *(["–"] * 4),
            )
        )
        lines.append(
            line(kind.title() + " always on", w.checked(k), g.checked(k, "direct")[0])
        )
        for name in ("first", "last"):
            lines.append(
                line(kind.title() + " switched, " + name, reason, tools[name][0])
            )
        costs.append(
            row(
                kind.title(),
                f"{cfg['parameters']:,}",
                f"{cfg['bytes']:,}",
                f"{reason['buffers']:.1f}",
                f"{reason['seconds']:.1f}",
                *(f"{tools[n][1]:.1f}" for n in ("first", "last")),
            )
        )
    return [
        *lines,
        "",
        "Both switched rows use the same unaided run. Files include one model and one adapter. GPU buffers sum model, adapter, context and compute allocations. Seconds count generation batches, excluding startup, tool execution and file checks.",
        "",
        "| Width | Parameters | Bytes | Buffers MiB | Reasoning and games s | First tools s | Last tools s |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    parser.add_argument("mode", choices=("cpu", "gpu"))
    args = parser.parse_args()
    (cpu if args.mode == "cpu" else gpu)(args.kind)
