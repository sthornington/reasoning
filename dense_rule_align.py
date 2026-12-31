"""Rebuild the very same fork contexts under each independently exported model."""

import subprocess
import sys
from pathlib import Path

import dense_fork_pack as pack
import dense_rule_fork as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, c, p, s = f.r, f.c, f.p, pack.s
ROOT = f.ROOT / "align"
EXE, READY = ROOT / "align", ROOT / "ready.json"
HISTORIES = (r.COMMON, r.LOCAL)
TARGETS = (r.DUAL, *pack.rank.ARMS)


def order(history):
    if history not in HISTORIES:
        raise ValueError("Unknown source")
    alternate = next(x for x in HISTORIES if x != history)
    return (history, alternate, *TARGETS, history)


def source():
    code = f.source(f.SITE)

    def change(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Native site runner changed")
        code = code.replace(old, new)

    change(
        'require(argc==4,"Expected model, adapter and first token");',
        'require(argc>=6 && argc%2==0,"Expected model pairs and first token");',
    )
    # Load at most one model at a time. Decoder.seen retains only CPU token
    # sequences. The original responses fix positions and both token labels.
    change(
        "    map_sites(d,transfer);",
        """
    for(int j=0;j<(argc-2)/2;j++) {
        if(j) {
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            model=llama_model_load_from_file(argv[2*j+2],mp);
            require(model && llama_model_n_layer(model)==26,"Wrong aligned model");
            vocab=llama_model_get_vocab(model);
            require(vocab && llama_vocab_n_tokens(vocab)==131072 &&
                    llama_vocab_eos(vocab)==eos,"Changed vocabulary");
            ctx=llama_init_from_model(model,cp);
            require(ctx && llama_n_ctx_seq(ctx)>=1536,"New context missing");
            batch=llama_batch_ext_init(ctx);
            adapter=llama_adapter_lora_init(model,argv[2*j+3]);
            require(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,
                    "New adapter failed");
            d.ctx=ctx; d.batch=batch; d.vocab=vocab;
        }
        d.compared.fill(false);
        transfer=Transfer{};
        std::cout<<"MODEL "<<j<<std::endl;
        map_sites(d,transfer);
        require(std::all_of(d.compared.begin(),d.compared.end(),[](bool x){return x;}),
                "Missing model rollback");
        std::cerr<<"Verified same positions "<<j<<std::endl;
    }""",
    )
    return code


def runtime():
    return {
        "source": digest(source()),
        "driver": checksum(Path(__file__)),
        "site": f.config(f.SITE),
    }


def built(path=READY):
    state = c.load(path, runtime())
    if state != {"binary": checksum(EXE)}:
        raise ValueError("Aligned probe changed")
    return state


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
        raise ValueError("Native test failed")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def marker(history):
    order(history)
    return ROOT / (history + ".json")


def setup(history, panel):
    arms = order(history)
    data = f.checked(f.SITE, history, panel)
    cfg, files, _ = r.layout(history, panel)
    registry = {history: files}
    for arm in arms[1:-1]:
        if arm in r.ARMS:
            registry[arm] = r.layout(arm, panel)[1]
        else:
            pack.verify(arm)
            registry[arm] = pack.paths(arm)
    cfg.update(
        executable=built(),
        source=runtime(),
        arms=list(arms),
        reference=read(f.marker(f.SITE, history))["digest"],
        deployment=read(pack.DONE)["digest"],
        fingerprints={k: [checksum(x) for x in paths] for k, paths in registry.items()},
    )
    return cfg, registry, data


def reflected(records):
    for a, b in zip(records[::2], records[1::2], strict=True):
        if a[1] == -1:
            continue
        for x, y in ((a, b), (b, a)):
            side, gap = x[3][0]
            swap, mirror = y[3][1]
            if (side, gap) != ((1, 0, 2)[swap], -mirror):
                raise ValueError(
                    "Full attention exchange did not mirror recipient logits"
                )


def validate(data, history, reference):
    if set(data) != set(order(history)[1:-1]):
        raise ValueError("Missing comparison")
    original = [x[0] for x in reference]
    for obs in data.values():
        if len(obs) != f.N:
            raise ValueError("Incomplete observations")
        records = [[*x[:3], v] for x, v in zip(reference, obs, strict=True)]
        f.validate(f.SITE, records, original)
        reflected(records)


def decode(text, history, reference):
    parts = text.split("\nMODEL ")
    arms = order(history)
    if len(parts) != len(arms) + 1 or not parts[-1].endswith("VERIFIED\n"):
        raise ValueError("Missing reloaded comparison")
    parts[-1] = parts[-1].removesuffix("VERIFIED\n").removesuffix("\n")
    data = {}
    for i, (part, arm) in enumerate(zip(parts[1:], arms, strict=True)):
        idx, body = part.split("\n", 1)
        if idx != str(i):
            raise ValueError("Unexpected model order")
        answers = f.decode(f.SITE, parts[0] + "\n" + body + "\nVERIFIED\n")
        if arm == history:
            if answers != reference:
                raise ValueError("Source or reopened source changed")
        else:
            if [x[:3] for x in answers] != [x[:3] for x in reference]:
                raise ValueError("Unmatched work positions")
            data[arm] = [x[3] for x in answers]
    validate(data, history, reference)
    return data


def checked(history, panel, file=None):
    cfg, _, reference = setup(history, panel)
    data = c.load(file or marker(history), cfg)
    validate(data, history, reference)
    return {
        history: reference,
        **{
            arm: [[*x[:3], v] for x, v in zip(reference, obs, strict=True)]
            for arm, obs in data.items()
        },
    }


def run(history):
    panel = f.g.study()
    path = marker(history)
    if path.exists():
        return checked(history, panel)
    cfg, registry, ref = setup(history, panel)
    args = [EXE, *registry[history], cfg["opening"]]
    for arm in order(history)[1:]:
        args.extend(registry[arm])
    log = path.with_suffix(".log")
    with log.open("w") as err:
        text = subprocess.check_output(
            list(map(str, args)),
            env=p.env(),
            text=True,
            input=r.encode(panel[1]),
            stderr=err,
        )
    if log.read_text(errors="replace").count("offloaded 27/27 layers to GPU") != len(
        order(history)
    ):
        raise ValueError("Unexpected placement")
    data = decode(text, history, ref)
    c.save(path, cfg, data, lambda file: checked(history, panel, file))
    print("Verified all files on", history, "work", flush=True)


def jobs():
    from campaign import Work

    cmd = (*f.g.c.d.job().command[:-2], "dense_rule_align.py")
    yield Work("rule-align-build", READY, (*cmd, "build"), (f.paths(f.SITE)[1],))
    for arm in HISTORIES:
        yield Work(
            "rule-align-" + arm,
            marker(arm),
            (*cmd, arm),
            (
                READY,
                pack.DONE,
                f.marker(f.SITE, arm),
                r.ref.marker(r.DUAL),
                f.marker(f.SITE, r.LOCAL),
                f.marker(f.SITE, r.COMMON),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
