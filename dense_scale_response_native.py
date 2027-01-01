"""Replay a deployment with its own last state or a second file's same-prompt state."""

from pathlib import Path

import dense_scale_response_probe as probe
from binding_portable import checksum
from skills_probe import digest

tr, j = probe.tr, probe.j
n = probe.native
SCRIPT = Path(__file__)
ROOT = probe.ROOT / "exchange"
BUILD = ROOT / "build.json"
EXE = ROOT / "exchange"
ARMS = ("before", "self", "other", "rollback")


def code():
    text = n.source()
    for old, new in [
        (
            "std::array<std::array<float, dim>,7> input;",
            "std::array<std::array<float, dim>,3> input;",
        ),
        ("for(int k=0;k<9;++k)", "for(int k=0;k<4;++k)"),
        (
            'check(!std::memcmp(tap.last[s].data(),tap.input[0].data(),dim*sizeof(float)),"Recipient drift before change");',
            """check(!std::memcmp(tap.last[44].data(),tap.input[0].data(),dim*sizeof(float)),"Different layer 22 input");
            if(tap.arm==0) tap.input[2]=tap.last[s];
            check(!std::memcmp(tap.last[s].data(),tap.input[2].data(),dim*sizeof(float)),"Recipient drift before change");""",
        ),
        ("tap.arm<8", "tap.arm<3"),
        (
            "auto *value=tap.input[tap.arm-1].data();",
            "auto *value=tap.input[tap.arm==1 ? 2 : 1].data();",
        ),
        ("int(k>0 && k<8)", "int(k>0 && k<3)"),
        ("if(k==1 || k==8)", "if(k==1 || k==3)"),
        (
            'check(bool(raw),"Missing winner");',
            """if(k==3) raw.write(reinterpret_cast<const char *>(state.input[2].data()),dim*sizeof(float));
        check(bool(raw),"Missing winner");""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Missing intervention site")
        text = text.replace(old, new)
    return text


def config():
    return {"script": checksum(SCRIPT), "source": digest(code()), "prior": n.built()}


def checked(path=BUILD):
    saved = j.c.load(path, config())
    if checksum(EXE) != saved:
        raise ValueError("Changed intervention executable")
    return saved


def build():
    if BUILD.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(code())
    n.pos.RUNNER.build(cpp, EXE)
    j.c.save(BUILD, config(), checksum(EXE), checked)


def job():
    from campaign import Work

    return Work(
        "response-position-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (n.BUILD,),
    )


if __name__ == "__main__":
    build()
