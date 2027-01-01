"""Use learned evidence margins to pick an action and measure a smaller output head."""

import sys
from functools import cache
from pathlib import Path

import dense_three_presence_fit as edit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

prev, t = edit.prev, edit.t
ROOT = edit.ROOT
BUILD = ROOT / "decoder.json"
SCRIPT = Path(__file__)
SESSIONS = ROOT / "sessions"


def program(mode):
    code = prev.program(mode)
    for old, new in (
        ("#include <vector>", "#include <vector>\n#include <memory>"),
        (
            "std::array<std::array<float,8448>,25> queries{};",
            """
    template<size_t K> using Matrix=std::array<std::array<float,8448>,K>;
    std::unique_ptr<Matrix<25>> full;
    std::unique_ptr<Matrix<23>> compact;
    std::array<std::array<float,3>,3> reader{};

    template<size_t K> void read_rows(std::ifstream &f, std::unique_ptr<Matrix<K>> &p) {
        p.reset(new Matrix<K>);
        f.read(reinterpret_cast<char*>(p->data()),sizeof(*p));
        check(bool(f),"Short projection file");
        for(const auto &a:*p) for(float v:a) check(std::isfinite(v),"Bad query");
    }""",
        ),
        (
            "f.read(reinterpret_cast<char*>(queries.data()),sizeof(queries));",
            """
        if(mode==7) read_rows(f,compact);
        else read_rows(f,full);
        if(mode>=6) f.read(reinterpret_cast<char*>(reader.data()),sizeof(reader));""",
        ),
        (
            "mode==0 || mode==1 || mode==2 || mode==-2 || mode==3 || mode==4",
            "mode>=4 && mode<=7",
        ),
        ("for(const auto &a:queries)", "for(const auto &a:reader)"),
        (
            "decision=project(v.data(),queries);",
            """
            if(mode==7) {
                auto y=project(v.data(),*compact);
                decision[0]=y[0];
                decision[1]=decision[2]=-1e20f;
                std::copy(y.begin()+1,y.end(),decision.begin()+3);
            } else decision=project(v.data(),*full);""",
        ),
        (
            "    int choose(const float *logits,int best) const {",
            """
    float margin(int k) const {
        check(scores.size()>=2,"Short evidence context");
        float val=scores[0][k];
        for(size_t i=1;i+1<scores.size();++i) val=std::max(val,scores[i][k]);
        return val-scores.back()[k];
    }

    int choose(const float *logits,int best) const {
        int slot=this->slot;""",
        ),
        (
            "        int token=-1;",
            """
        if(mode>=6 && slot<=2) {
            float a=margin(2), b=margin(4);
            std::array<float,3> logits3;
            for(size_t i=0;i<3;++i)
                logits3[i]=a*reader[i][0]+b*reader[i][1]+reader[i][2];
            slot=std::max_element(logits3.begin(),logits3.end())-logits3.begin();
        }
        int token=-1;""",
        ),
        ("else if(slot==6 || (mode!=4 && (slot==14 || slot==18)))", "else if(slot==6)"),
        ("mode==4 && slot==14", "slot==14"),
        ("mode==4 && slot==18", "slot==18"),
    ):
        if code.count(old) != 1:
            raise ValueError("Changed decoder template: " + old)
        code = code.replace(old, new)
    return code


def config(arm):
    return {
        "script": checksum(SCRIPT),
        "arm": arm,
        "decoder": stage().built(),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "file": edit.checked()["files"][edit.BASE if arm == edit.RESET else arm],
        "fit": read(edit.READY)["digest"],
        "panel": digest(prev.inputs()),
        "prior": read(prev.stage().marker(prev.edit.RESET))["digest"],
    }


def checked(arm, file=None):
    path = stage().marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Damaged availability output")
    items = t.b.parse(raw.read_bytes(), prev.N)
    if arm == edit.BASE and items[0] != prev.checked(prev.edit.BOTH)[0]:
        raise ValueError("Different original commands")
    if arm == edit.RESET and items[0] != checked(edit.BASE)[0]:
        raise ValueError("Changed replies after restoration")
    return items


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t)
    z.ROOT, z.BUILD, z.e, z.N = ROOT, BUILD, edit, prev.N
    z.inputs, z.config, z.program, z.checked = prev.inputs, config, program, checked
    spec, built = z.spec, z.built
    z.spec = lambda: {
        **spec(),
        "presence": checksum(SCRIPT),
        "base_decoder": prev.stage().built(),
    }
    z.built = lambda file=BUILD: built(file)
    return z


def tool_config(arm):
    return {
        "driver": checksum(SCRIPT),
        "decoder": config(arm),
        "original": read(prev.sessions().marker(prev.edit.RESET))["digest"],
        "benchmark": edit.d.tools.old.config(t.base.b.MAIN),
    }


@cache
def sessions():
    z = t.f.p.tr.trial.isolate(edit.d.tools)
    z.trial, z.e, z.config, z.ROOT = stage(), edit, tool_config, SESSIONS
    s = z.stage()
    verify = s.checked

    def check(arm, file=None):
        out = verify(arm, file)
        if arm == edit.BASE:
            parent = prev.sessions().checked(prev.edit.BOTH)
            if out[:2] != parent[:2] or out[4] != parent[4]:
                raise ValueError("Original evidence behavior changed")
        return out

    s.checked = check
    return s


def jobs():
    from campaign import Work

    yield Work(
        "three-presence-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (prev.BUILD, edit.capture.READY),
    )
    deps = [
        BUILD,
        edit.READY,
        prev.stage().marker(prev.edit.RESET),
        prev.sessions().marker(prev.edit.RESET),
    ]
    for label, engine in (("search", sessions()), ("direct", stage())):
        for arm in edit.ORDER:
            path = engine.marker(arm)
            yield Work(
                "three-presence-" + label + "-" + arm,
                path,
                (*t.j.c.d.job().command[:-2], SCRIPT.name, label, arm),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        elif sys.argv[1] == "search":
            SESSIONS.mkdir(parents=True, exist_ok=True)
            sessions().run(sys.argv[2])
        elif sys.argv[1] == "direct":
            stage().run(sys.argv[2])
        else:
            raise ValueError("Unknown availability test")
