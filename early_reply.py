"""Instrument the frozen deliberation runner to score premature stops after inference."""

import subprocess

import rule_brief as b
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, t = b.d, b.t
ROOT = b.ROOT / "ends"
# The expected labels follow all prompts on stdin. They are read only after
# freeing the generation context. Early replies stay inside the scorer.
SCORER = r"""
    require(early.size()==size_t(count),"Missing stop information");
    std::vector<std::string> gold(count);
    for(auto & answer:gold) require(bool(std::cin>>answer),"Missing score reference");
    for(int i=0;i<count;++i) {
        if(early[i].empty()) {
            std::cout<<"skip\n";
            continue;
        }
        auto & raw=early[i];
        require(raw.back()==2,"Invalid premature stop");
        raw.pop_back();
        std::array<char,8192> buffer{};
        int length=raw.empty() ? 0 : llama_detokenize(vocab,raw.data(),int(raw.size()),
                                buffer.data(),int(buffer.size()),false,false);
        require(length>=0,"Long premature stop");
        std::string reply(buffer.data(),length);
        auto start=reply.find_first_not_of(" \t\r\n\v\f");
        reply=start==std::string::npos ? "" : reply.substr(start,reply.find_last_not_of(" \t\r\n\v\f")-start+1);
        for(auto & c:reply) if(c>='A' && c<='Z') c=char(c-'A'+'a');
        std::cout<<(reply==gold[i] ? "right" : reply==gold[i^1] ? "opposite" : "other")<<'\n';
    }
"""
STATES = ("skip", "right", "opposite", "other")


def program():
    source = d.CPP.read_text()
    for before, after in (
        ('#include "timed_rows.cpp"', f'#include "{t.CPP.resolve()}"'),
        ("struct Boundary {", "static std::vector<Tokens> early;\nstruct Boundary {"),
        (
            "std::vector<Boundary> info(n);",
            "std::vector<Boundary> info(n);\n    std::vector<Tokens> trace(n);",
        ),
        (
            "if(next[j]==35 || next[j]==2) {",
            "trace[i].push_back(next[j]);\n            if(next[j]==35 || next[j]==2) {",
        ),
        (
            "    return info;",
            '    for(int i=0;i<n;++i) early.push_back(info[i].state=="early" ? trace[i] : Tokens{});\n    return info;',
        ),
        ("    llama_model_free(model);", SCORER + "\n    llama_model_free(model);"),
    ):
        if source.count(before) != 1:
            raise ValueError("Frozen runner no longer matches instrumentation")
        source = source.replace(before, after)
    return source


def marker(panel):
    if panel not in b.PANELS:
        raise ValueError("Unknown comparison")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    return Work(
        "early-reply-" + panel.lower(),
        marker(panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "early_reply.py",
            panel,
        ),
        (b.marker(panel),),
    )


def config(panel):
    cfg, items = b.config(panel)
    original = read(b.marker(panel))
    if cfg != original["config"] or digest(original["data"]) != original["digest"]:
        raise ValueError("Changed brief experiment")
    d.validate(original["data"])
    if any(
        not name.isascii()
        or not name.isalpha()
        or name.lower() == items[i ^ 1][1].lower()
        for i, (_, name) in enumerate(items)
    ):
        raise ValueError("Need distinct ASCII names")
    return (
        {
            "run": digest(original),
            "code": digest(program().replace(str(t.CPP.resolve()), t.CPP.name)),
            "version": 1,
        },
        cfg,
        items,
        original["data"],
    )


def compare(data, observed, labels):
    if data["work"] != observed["work"] or any(
        data["modes"][k][f] != observed["modes"][k][f]
        for k in t.MODES
        for f in ("scores", "lengths")
    ):
        raise ValueError("Changed work or reply on replay")
    validate(data, labels)


def validate(data, labels):
    if len(labels) != len(data["work"]) or any(
        x not in STATES or (x == "skip") != (v[0] != "early")
        for x, v in zip(labels, data["work"], strict=True)
    ):
        raise ValueError("Missing stop or wrong category")


def accept(data, labels, mode):
    validate(data, labels)
    result = data["modes"][mode]
    flags = []
    total = 0
    for kind, entry, score, length in zip(
        labels, data["work"], result["scores"], result["lengths"], strict=True
    ):
        if kind == "skip":
            flags.append(score)
            total += entry[2] + length
        else:
            flags.append("correct" if kind == "right" else "wrong")
            total += entry[1] + 1
    return flags, total


def checked(panel):
    doc = read(marker(panel))
    cfg, _, _, data = config(panel)
    if cfg != doc["config"] or digest(doc["labels"]) != doc["digest"]:
        raise ValueError("Changed early stops")
    validate(data, doc["labels"])
    return data, doc["labels"]


def run(panel):
    cfg, setup, items, prior = config(panel)
    path = t.m.t.path(t.m.BASE)
    if checksum(path) != setup["model"]:
        raise ValueError("Changed weights")
    ROOT.mkdir(parents=True, exist_ok=True)
    source, exe = ROOT / "audit.cpp", ROOT / "audit"
    source.write_text(program())
    t.build(source, exe)
    text = " ".join(map(str, setup["rows"])) + "\n" + str(len(items)) + "\n"
    text += "".join(str(len(p)) + " " + " ".join(map(str, p)) + "\n" for p, _ in items)
    text += "\n".join(name.lower() for _, name in items) + "\n"
    with marker(panel).with_suffix(".log").open("wb") as fp:
        proc = subprocess.run(
            [str(exe), str(path)],
            input=text.encode(),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
    lines = proc.stdout.decode("ascii").splitlines()
    labels = lines[-len(items) :]
    replay = d.parse("\n".join(lines[: -len(items)]), items)
    compare(prior, replay, labels)
    if checksum(path) != setup["model"] or cfg != config(panel)[0]:
        raise ValueError("Runtime changed")
    write(marker(panel), {"config": cfg, "labels": labels, "digest": digest(labels)})
    checked(panel)
    print(panel, {x: labels.count(x) for x in STATES})


def report():
    from signed_transfer import answers

    values = []
    for panel in b.PANELS:
        if not marker(panel).exists():
            continue
        data, labels = checked(panel)
        bench = t.PANELS[panel]
        ref = answers(bench.questions(), bench.checked("teacher", 768)[0]["rows"])
        for k in ("00", "10"):
            before = t.e.pairs(data["modes"][k]["scores"])
            flags, total = accept(data, labels, k)
            after = t.e.pairs(flags)
            values.append(
                row(
                    panel,
                    t.MODES[k],
                    labels.count("right"),
                    labels.count("opposite"),
                    labels.count("other"),
                    flags.count("correct"),
                    len(before),
                    len(after),
                    len(after - before),
                    len(before - after),
                    len(after & ref),
                    len(ref - after),
                    total,
                )
            )
    if not values:
        return []
    return [
        "### Did a complete answer appear before the premature stop?",
        "",
        "The [stop audit](ACTIVATIONS.md#did-the-student-give-an-answer-before-closing-the-work-field) accepts the entire reply before an early stop instead of forcing a new answer. Right, opposite and other categorize premature stops only. No reference is available to the model. On every replay the stopping states, lengths and original scores had to agree on all 144 questions. Non-early replies remain as originally scored. The last two success counts compare the resulting pairs with the 120B teacher at 768 tokens.",
        "",
        "| Panel | Answer timing | Right | Opposite | Other | Correct /144 | Before /72 | After /72 | Gained | Lost | Teacher kept | Missed | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *values,
        "",
    ]


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
