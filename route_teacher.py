"""One-token, matched-map control using the same teacher with a smaller cache."""

from loop_tasks import OUT, one_token
from teach_large import LargeTeacher

if __name__ == "__main__":
    teacher = LargeTeacher(memory_fraction=0.695)
    for split in ("route", "route_changed"):
        one_token(
            teacher, split, OUT / "transfer" / "teacher" / f"{split}.json", teacher=True
        )
