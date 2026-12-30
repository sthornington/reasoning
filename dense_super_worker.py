"""Opt-in worker methods for a dedicated, offline teacher invocation."""

from dense_super_tap import Tape
from gb10_worker import ReleaseCacheEarly


class Reader(ReleaseCacheEarly):
    def begin_residual_measurement(self, prompts, site, delta):
        if getattr(self, "_residual_tape", None) is not None:
            raise ValueError("Overlapping teacher hooks")
        self._residual_tape = Tape(self.get_model().model, prompts, site, delta)
        return True

    def finish_residual_measurement(self):
        tape = self._residual_tape
        self._residual_tape = None
        raw = tape.close()
        if [idx for idx, _ in tape.indices] != list(range(len(tape.prompts))):
            raise ValueError("Teacher model split or reordered the batch")
        return raw
