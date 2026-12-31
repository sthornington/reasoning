import unittest
from types import SimpleNamespace

import dense_curve_pack_report as r

p = r.pack


class CurvatureSelection(unittest.TestCase):
    def test_gram_scores(self):
        import numpy as np

        x = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 4.0]])
        y = np.array([1.0, 3.0])
        masks = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 0], [0, 1, 1]])
        expected = np.sum((masks @ x.T - y) ** 2, axis=1) / (y @ y)
        np.testing.assert_allclose(p.losses(x, y, masks), expected)

    def test_packing_order(self):
        import numpy as np

        kind = SimpleNamespace(name="Q3_K")
        data = np.arange(p.parts.HIDDEN * 3 * 110, dtype=np.uint8)
        tensor = SimpleNamespace(
            tensor_type=kind,
            n_elements=p.parts.HIDDEN * 3 * 256,
            data=data,
            name=p.NAMES[-1],
        )
        expected = data.reshape(p.parts.HIDDEN, 3, 110)
        self.assertEqual(p.select(tensor, [1, 2]), expected[:, 1:, :].tobytes())
        tensor.name = p.NAMES[0]
        self.assertEqual(p.select(tensor, [1, 2]), data.reshape(3, -1)[1:].tobytes())
        a = np.arange(32 * 768).reshape(32, 768)
        np.testing.assert_array_equal(p.sliced(a, [1, 2]), a[:, 256:])
        self.assertEqual(p.nested([[0, 1, 4, 6]], [[0, 4]]), [[0, 2]])
        with self.assertRaises(ValueError):
            p.nested([[0, 1, 2]], [[1, 3]])
        with self.assertRaises(ValueError):
            p.nested([[1, 2]], [[1, 1]])

    def test_qualify(self):
        ref = {"solved": {0, 1}, "conflict": {0}}
        joint = {"solved": {0, 1, 2}, "conflict": {0, 1}}
        scores = {k: ref for k in p.ARMS}
        scores[p.JOINT] = joint
        self.assertTrue(r.qualify(scores))
        joint["solved"] = {0, 2, 3}
        self.assertFalse(r.qualify(scores))
        joint["solved"] = {0, 1, 2}
        scores[p.ORDINARY] = joint
        self.assertFalse(r.qualify(scores))
        self.assertEqual(r.compare({0, 1}, {1, 2, 3}), [2, 1])

    def test_jobs(self):
        tasks = list(r.exp.jobs())
        self.assertEqual(len({j.marker for j in tasks}), 7)
        self.assertTrue({t.marker for t in tasks[1:-1]}.issubset(tasks[-1].requires))
        self.assertIs(r.exp.stage().cases, r.exp.panel.cases)
        self.assertIsNot(r.exp.stage(), r.exp.runner)
