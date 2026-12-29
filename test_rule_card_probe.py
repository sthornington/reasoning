from unittest import TestCase

import rule_card_probe as p


class CardTests(TestCase):
    def test_always_web_and_card(self):
        import rule_card_report as report

        for token, expected in ((1488, (48, 0, 0, 48)), (19267, (48, 0, 48, 0))):
            rows = report.original([token] * p.trace.COUNT)
            self.assertEqual(rows["Familiar"], expected)
        responses = [19267, 19267, 1488, 57445] * 144
        self.assertEqual(report.original(responses)["Catalog B"], (96, 24, 48, 48))
        self.assertRaises(ValueError, report.original, responses[:-1])

    def test_cases(self):
        import numpy as np

        y = p.labels()
        self.assertEqual(y.shape, (96, 2))
        self.assertTrue(np.all(y.reshape(24, 4, 2).sum(1) == 0))
        self.assertEqual(np.sum(y[:, 0] == y[:, 1]), 48)
        self.assertEqual(p.metrics([1, 1, -1, -1]), [4, 2, 1, 2, 2])
        self.assertEqual(p.metrics([1, 1, 1, 1]), [2, 0, 0, 2, 0])
        self.assertEqual(p.metrics([-1, 1, 2, -2]), [2, 1, 0, 1, 1])
        self.assertRaises(ValueError, p.metrics, [1, 1, 2])
        self.assertRaises(ValueError, p.metrics, [1, 1, 2, float("nan")])

    def test_no_leakage(self):
        import numpy as np

        x = np.random.default_rng(4).normal(size=(576, 37))
        y = p.labels()
        gram = p.normalized_gram(x)
        fit = np.arange(16, 96)
        test = np.arange(16)
        expected = p.predict(gram, y, fit, test)
        y[:16] = 0
        self.assertTrue(np.array_equal(p.predict(gram, y, fit, test), expected))
        x[16:96] *= 2
        x[96:] = np.roll(x[96:], 7, 0)
        self.assertTrue(
            np.allclose(p.predict(p.normalized_gram(x), y, fit, test), expected)
        )
        self.assertRaises(ValueError, p.predict, gram, y, fit, fit)
        self.assertRaises(ValueError, p.predict, gram, y, [96], test)

    def test_scale_and_reference(self):
        import numpy as np

        x = np.random.default_rng(18).normal(size=(576, 29))
        y = p.labels()
        gram = p.normalized_gram(x)
        z = x / np.sqrt((x**2).mean(1, keepdims=True))
        z -= z[:96].mean(0)
        lam = p.PENALTY * np.mean((z[:96] ** 2).sum(1))
        w = np.linalg.solve(z[:96].T @ z[:96] + lam * np.eye(29), z[:96].T @ y)
        self.assertTrue(
            np.allclose(
                p.predict(gram, y, np.arange(96), np.arange(96, 576)), z[96:] @ w
            )
        )

    def test_perfect_signal(self):
        import numpy as np

        x = np.tile([1.0, 1.0, -1.0, -1.0], 144)
        scores = p.decide(p.normalized_gram(x[:, None]))
        for panel, (a, z) in p.PANELS.items():
            n = z - a
            self.assertEqual(scores[0][panel], [n, n // 2, n // 4, n // 2, n // 2])
        self.assertEqual(scores[1]["Other exhibits"][0], 96)
        fake = {"Fit folds": [95, 48, 23, 48, 47], "Reworded": [96, 48, 24, 48, 48]}
        self.assertEqual(p.choose([scores, [fake, fake], scores])[0], 0)
        config = {"layers": 1}
        record = {"selected": [0, 0], "sites": [scores, scores]}
        p.validate(config, record)
        self.assertRaises(
            ValueError, p.validate, config, {**record, "selected": [1, 0]}
        )
        scores[0]["Reworded"][2] = 25
        self.assertRaises(ValueError, p.validate, config, record)

    def test_queue(self):
        for name in p.trace.ARMS:
            self.assertIn(p.trace.marker(name), p.job(name).requires)
            self.assertIn(p.trace.t.bands.DONE, p.trace.job(name).requires)
