"""The native mask must leave the original and restored routes intact."""

from unittest import TestCase

import dense_three_mask_report as report

trial, fit = report.trial, report.fit


class MaskTest(TestCase):
    def test_packing(self):
        self.assertEqual(fit.flags([]), bytes(266))
        ids = [(i, k - 1) for i, k in enumerate(fit.rank.SIZES)]
        a = fit.flags(ids)
        self.assertEqual(sum(a), 13)
        cursor = 0
        for n in fit.rank.SIZES:
            self.assertEqual(a[cursor : cursor + n], bytes(n - 1) + b"\1")
            cursor += n
        with self.assertRaises(ValueError):
            fit.flags([(0, 0), (0, 0)])
        with self.assertRaises(ValueError):
            fit.flags([(12, fit.rank.SIZES[12])])

    def test_decoder(self):
        for kind in fit.KINDS:
            src = fit.program(kind)
            self.assertIn("bridge.layer=0; bridge.used=0;", src)
            self.assertIn("bridge.layer==13 && bridge.used==bridge.drop.size()", src)
            self.assertIn("std::array<unsigned char,266> drop", src)
            self.assertIn("std::fill_n(buffer.data()+j+i*256,256,0.0f);", src)
            self.assertIn(
                "ggml_backend_tensor_set(t,buffer.data(),0,n*sizeof(float))", src
            )
            self.assertIn("for(size_t j=0;j<n;j+=channels)", src)
            self.assertIn("if(early) {head.mask(t); return true;}", src)

    def test_paths(self):
        self.assertEqual(fit.head(fit.BASE), fit.head(fit.RESET))
        self.assertEqual(len({fit.head(a) for a in fit.ORDER}), 13)
        self.assertEqual(len(set(report.milestones())), 2)
        for p in trial.PANELS:
            jobs = list(trial.jobs(p))
            for i, j in enumerate(jobs):
                self.assertIn(fit.READY, j.requires)
                self.assertEqual(j.marker, trial.marker(p, fit.ORDER[i]))
                self.assertIn(trial.parent.marker(p, fit.local.RESET), j.requires)
                self.assertEqual(j.command[-3:], (trial.SCRIPT.name, p, fit.ORDER[i]))
                if p == trial.TOOLS:
                    self.assertIn(trial.marker(trial.CROSS, fit.RESET), j.requires)
                self.assertTrue(all(v.marker in j.requires for v in jobs[:i]))
        stage = trial.experiment().stage(trial.CROSS)
        self.assertEqual(stage.runner.EXE, fit.native(fit.LOGIC).EXE)
        env = trial.experiment().evidence().Engine.generate.__globals__
        self.assertEqual(env["binary"](11), fit.native(fit.TOOLS).EXE)
        for a in fit.ORDER:
            self.assertEqual(env["b"].vector(a), fit.head(a))
            self.assertEqual(stage.gain.head(a), fit.head(a))
