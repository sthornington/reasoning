"""Gather student features along both openings of verified teacher responses."""

import math
import subprocess
import sys
from pathlib import Path

import dense_budget_trial as prior
import dense_deliberation_capture as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, c, e = d.b, d.c, d.e
ROOT = prior.pack.ROOT / "actions"
FILES = ("peak-23", "mean-16", "even-23", "peak-16", "even-16")
TOKENS = 15
STEPS = 10
N = 2 * d.TRAIN * STEPS + d.GUARD


def directory(k):
    if k not in FILES:
        raise ValueError("Unknown layout")
    return ROOT / k


def marker(k):
    return directory(k) / "measure.json"


def trace(k):
    return directory(k) / "features.bin"


def responses():
    rows = b.checked(b.TEACHER)[1]["trials"]["768"]["rows"][: d.TRAIN]
    items = list(b.cases.cases())[: d.TRAIN]
    if len(rows) != 160 or {q["identity"] for q in items} != set(range(8)):
        raise ValueError("Wrong split")
    result = []
    for q, r in zip(items, rows, strict=True):
        if not b.cases.score(q, r, 768)[-1]:
            raise ValueError("Teacher made an error")
        word, card, value = r[0].split()
        if len(card) != 3 or len(value) != 3 or word != q["gold"] or value[1] != ".":
            raise ValueError("Wrong format")
        result.append((card, value))
    return result


def requests():
    inputs = d.prompts()
    for ids, (card, value) in zip(inputs[: d.TRAIN], responses(), strict=True):
        for word in ("YES", "NO"):
            yield ids, f"{word} {card} {value}"
    for ids in inputs[d.TRAIN :]:
        yield ids, "-"


RUN = r"""
static void run(Network &net, std::ofstream &file) {
    int n;
    require(bool(std::cin>>n) && n==416,"Wrong sample count");
    auto *vocab=llama_model_get_vocab(net.model);
    std::vector<int> ids;
    for(std::string s:{" YES"," NO"," ",".","0","1","2","3","4","5","6","7","8","9"}){
        int tok;
        require(llama_tokenize(vocab,s.data(),s.size(),&tok,1,false,false)==1,"Split token");
        ids.push_back(tok);
    }
    ids.push_back(llama_vocab_eos(vocab));
    for(int x:ids) std::cout<<x<<' ';
    std::cout<<'\n'<<std::setprecision(10);
    for(int i=0;i<n;++i) {
        int len;
        require(bool(std::cin>>len) && len>0 && len<=512,"Bad input");
        std::vector<int> seq(len);
        for(auto &v:seq) require(bool(std::cin>>v) && v>=0 && v<Vocab,"Bad token");
        require(std::cin.get()=='\n',"Missing separator");
        std::string line;
        std::getline(std::cin,line);
        int take = i<320?10:1;
        if(take==10){
            line=" "+line;
            int out[16];
            require(llama_tokenize(vocab,line.data(),line.size(),out,16,false,false)==9
                    && out[0]==ids[i%2],"Wrong target");
            seq.insert(seq.end(),out,out+9);
        } else require(line=="-","Expected guard");
        require(seq.size()<=512,"Input too long");
        auto eval=[&](){
            net.tap.hits=0;
            net.tap.feature.resize(take*FF);
            net.tap.state.resize(take*Hidden);
            return net.forward(seq);
        };
        auto scores=eval();
        if(i%32==0 || i+1==n){
            auto f=net.tap.feature,s=net.tap.state;
            require(scores==eval() && f==net.tap.feature && s==net.tap.state,"Failed repeat");
        }
        for(int j=0;j<take;++j){
            const float *row=llama_get_logits_ith(net.ctx,j-take);
            require(row,"Missing scores");
            int best=0, other=-1;
            for(int t=0;t<Vocab;++t){
                require(std::isfinite(row[t]),"Nonfinite logit");
                if(row[t]>row[best]) {other=best;best=t;}
                else if(t!=best && (other==-1 || row[t]>row[other])) other=t;
            }
            int label=take==1?-1:(j==9?ids.back():seq[len+j]);
            require(take==1 || std::find(ids.begin(),ids.end(),label)!=ids.end(),"Bad target");
            std::cout<<i<<' '<<j<<' '<<len<<' '<<label<<' '<<best<<' '<<other<<' '
                     <<row[best]<<' '<<row[other];
            for(int tok:ids) std::cout<<' '<<row[tok];
            std::cout<<'\n';
            for(auto *v:{&net.tap.feature,&net.tap.state}) {
                size_t width=v->size()/take;
                auto *p=v->data()+width*j;
                for(size_t k=0;k<width;++k) require(std::isfinite(p[k]),"Nonfinite capture");
                require(bool(file.write(reinterpret_cast<char*>(p),width*sizeof(float))),"Short write");
            }
        }
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing input");
}
"""


def sources(width, count):
    head, body, code = d.narrow.sources()
    for old, new in (
        (f"{d.narrow.SIZE}ULL", f"{count}ULL"),
        ("idx,j==tap.n-1", "idx,j>=tap.n-int(tap.feature.size()/FF)"),
    ):
        if body.count(old) != 1:
            raise ValueError("Changed network")
        body = body.replace(old, new)
    code = (
        code[code.index('#include "network_head.h"') : code.index("static void run(")]
        + RUN
        + code[code.index("int main(") :]
    )
    if code.count(f"int FF={d.narrow.HIDDEN};") != 1:
        raise ValueError("Changed capture")
    return (
        head[head.index("#include") :],
        body,
        code.replace(f"int FF={d.narrow.HIDDEN};", f"int FF={width};"),
    )


def shape(info):
    params = info["parameters"] - 4 * sum(
        d.DIM + info["widths"][i] for i in prior.pack.p.ADAPTED
    )
    return info["widths"][-1], params


def config(k):
    info, files = prior.pack.verify(k)
    width, count = shape(info)
    source = sources(width, count)
    return {
        "study": checksum(Path(__file__)),
        "runner": digest(source),
        "executable": checksum(directory(k) / "capture"),
        "runtime": e.m.p.runtime(),
        "width": width,
        "inputs": digest(list(requests())),
        "teacher": read(b.marker(b.TEACHER))["digest"],
        "layout": k,
        **{j: info[j] for j in ("parameters", "bytes", "model", "adapter")},
    }, files


def labels(text, ids):
    if text == "-":
        return [-1]
    word, card, value = text.split()
    symbols = ["YES", "NO", " ", ".", *list("0123456789")]
    target = [word, " ", *card, " ", *value]
    return [ids[symbols.index(s)] for s in target] + [2]


def checked(k, path=None):
    cfg, _ = config(k)
    data = c.load(path or marker(k), cfg)
    ids = data["tokens"]
    if (
        len(set(ids)) != TOKENS
        or len(ids) != TOKENS
        or ids[:2] != [b.n.YES, b.n.NO]
        or ids[-1] != 2
        or any(not 0 <= x < 131072 for x in ids)
    ):
        raise ValueError("Wrong response vocabulary")
    if (
        trace(k).stat().st_size != 4 * N * (cfg["width"] + d.DIM)
        or checksum(trace(k)) != data["digest"]
    ):
        raise ValueError("Wrong capture")
    expected = [
        (i, j, len(seq), y)
        for i, (seq, line) in enumerate(requests())
        for j, y in enumerate(labels(line, ids))
    ]
    if len(expected) != N or len(data["records"]) != N:
        raise ValueError("Wrong history count")
    for spec, rec in zip(expected, data["records"], strict=True):
        _, _, _, _, h, q, s, v, *scores = rec
        if (
            list(spec) != rec[:4]
            or len(scores) != TOKENS
            or not 0 <= h < 131072
            or not 0 <= q < 131072
            or h == q
            or s < v
            or not all(math.isfinite(x) and x <= s for x in [s, v, *scores])
            or any(
                x != (s if t == h else v)
                for t, x in zip(ids, scores, strict=True)
                if t in (h, q)
            )
        ):
            raise ValueError("Unmatched predictions")
    return data


def capture(k):
    if marker(k).exists():
        return checked(k)
    folder = directory(k)
    folder.mkdir(parents=True, exist_ok=True)
    info, _ = prior.pack.verify(k)
    for name, text in zip(
        ("network_head.h", "network_body.h", "observe.cpp"),
        sources(*shape(info)),
        strict=True,
    ):
        (folder / name).write_text(text)
    exe = folder / "capture"
    e.m.p.p.BUILD.build(folder / "observe.cpp", exe)
    cfg, files = config(k)
    batch = list(requests())
    txt = (
        str(len(batch))
        + "\n"
        + "".join(
            f"{len(p)}\n" + " ".join(map(str, p)) + "\n" + line + "\n"
            for p, line in batch
        )
    )
    tmp = trace(k).with_suffix(".partial")
    log = folder / "trace.log"
    with log.open("wb") as err:
        output = subprocess.check_output(
            [exe, *files, tmp, "gpu"], input=txt.encode(), env=e.m.p.env(), stderr=err
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete offload")
    lines = output.decode().splitlines()
    records = []
    for line in lines[1:]:
        y = line.split()
        records.append([*map(int, y[:6]), *map(float, y[6:])])
    tmp.replace(trace(k))
    raw = {
        "tokens": list(map(int, lines[0].split())),
        "digest": checksum(trace(k)),
        "records": records,
    }
    c.save(marker(k), cfg, raw, lambda file: checked(k, file))
    print("Verified token trajectories", k, len(records), flush=True)


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            f"action-capture-{k}",
            marker(k),
            (*d.CMD[:-1], "dense_action_capture.py", k),
            (prior.marker(k, prior.t.BOUND), b.marker(b.TEACHER), d.CALIB.INPUTS),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        capture(sys.argv[1])
