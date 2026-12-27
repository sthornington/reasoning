"""Same dimensions and selection criterion, different channel organization."""

import fcntl

import block_pair as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b = p.b
ORDERS = dict(zip(b.CONTROLS, p.ORDERS, strict=True))


def settings(k):
    arm = ORDERS[k]
    data = p.checked()[arm]
    return {
        **b.spec(),
        "parent": b.o.t.checked(arm)["sha256"],
        "order": arm,
        "criterion": "cut-joint",
    }, [{k: x["cut-joint"]} for x in data]


def checked(k):
    with b.o.t.source_snapshot():
        cfg, plan = settings(k)
    data = read(b.EXTRA_DONE)
    meta = read(b.path(k).with_suffix(".json"))
    if (
        meta != {**cfg, "sha256": data[k], "format": k, "plan": digest(plan)}
        or b.path(k).stat().st_size != cfg["bytes"]
        or len(set(data.values())) != len(ORDERS)
    ):
        raise ValueError("Different ablation")
    return meta


def export():
    files = {}
    g = b.f.o.tensors.library()
    for k, arm in ORDERS.items():
        cfg, plan = settings(k)
        file = b.o.t.path(arm)
        if checksum(file) != cfg["parent"]:
            raise ValueError("Changed source")
        book = g.GGUFReader(str(file))
        files[k] = b.export(g, book, cfg, plan, k)
        if checksum(file) != cfg["parent"]:
            raise ValueError("Failed source check")
        print("Verified", k, flush=True)
    if len({*files.values(), b.checked("cut-joint")["sha256"]}) != 3:
        raise ValueError("Repeated file")
    write(b.EXTRA_DONE, files)


def job():
    from campaign import Work

    return Work(
        "cut-order-files", b.EXTRA_DONE, ("./run-block-cut", "--orders"), (p.DONE,)
    )


if __name__ == "__main__":
    with (b.BASE / "ordered.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not b.EXTRA_DONE.exists():
            export()
        for k in ORDERS:
            checked(k)
