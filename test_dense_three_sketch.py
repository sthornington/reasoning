"""Check the projector, the actual native factor calculation and all three job chains."""

import shutil
import struct
import subprocess
import tempfile
from itertools import pairwise
from pathlib import Path
from unittest import TestCase, skipUnless

import dense_three_local_fit as reference
import dense_three_sketch_report as report
import dense_three_sketch_trial as t

f = t.fit


def methods(k):
    code = t.runner.program(k)
    return code[code.index("    int32_t rank=0;") : code.index("    int stage=0;")]


def executable(root):
    source = root / "test.cpp"
    exe = root / "test"
    code = (
        """
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <stdexcept>
constexpr int width=2816,hidden=5120,GGML_TYPE_F32=0;
struct ggml_tensor {int type=0; int ne[1]; float *data;};
static void check(bool ok,const char *msg){ if(!ok) throw std::runtime_error(msg); }
static bool ggml_is_contiguous(ggml_tensor *){ return true; }
static int64_t ggml_nelements(ggml_tensor *t){ return 2*t->ne[0]; }
static void ggml_backend_tensor_get(ggml_tensor *t,void *out,size_t off,size_t n){
    std::memcpy(out,reinterpret_cast<char*>(t->data)+off,n);
}
struct Mini {
    int channel[4]={7,14,26,515};
"""
        + methods(t.runner.LOGIC)
        + """
};
int main(int argc,char **argv){
    std::ifstream f(argv[1],std::ios::binary);
    Mini m;
    m.read_delta(f);
    check(bool(f) && f.peek()==EOF,"Wrong size");
    float input[width+8], x[2*width]={},g[2*hidden]={},u[2*hidden]={};
    ggml_tensor norm={0,{width},x}, gate={0,{hidden},g}, up={0,{hidden},u};
    while(std::cin.read(reinterpret_cast<char*>(input),sizeof(input))){
        std::memcpy(x+width,input,sizeof(float)*width);
        for(int j=0;j<4;++j){
            g[hidden+m.channel[j]]=input[width+j];
            u[hidden+m.channel[j]]=input[width+j+4];
        }
        m.initial=true;
        m.seen=0;
        m.measure(&norm,1);
        m.measure(&up,4);
        m.measure(&gate,2);
        double d=m.adjustment();
        std::cout.write(reinterpret_cast<const char*>(&d),sizeof(d));
    }
}
"""
    )
    source.write_text(code)
    subprocess.run(["g++", "-O2", "-std=c++17", source, "-o", exe], check=True)
    return exe


class TestSketch(TestCase):
    def test_gradient(self):
        import numpy as np

        rng = np.random.default_rng(882)
        a = rng.normal(size=(65, 8))
        target = f.signal(a)
        x = rng.normal(size=24)
        _, derivative = f.loss(x, a, target)
        step = 1e-5
        numerical = [
            (f.loss(x + d, a, target)[0] - f.loss(x - d, a, target)[0]) / (2 * step)
            for d in np.eye(x.size) * step
        ]
        np.testing.assert_allclose(derivative, numerical, atol=1.0e-8)

    def test_claim(self):
        import numpy as np

        rng = np.random.default_rng(332)
        x = rng.normal(size=(128, 45))
        w = rng.normal(size=(45, 8)) / 10
        wanted = x @ rng.normal(size=(45, 4)) @ f.structure().T / 10
        h = wanted - x @ w
        held, projectors = f.study(x, h, w, np.arange(len(x)) % 4)
        for a, proj in projectors.items():
            self.assertEqual(proj.shape, (8, f.SIZE[a]))
            np.testing.assert_allclose(proj.T @ proj, np.eye(f.SIZE[a]), atol=1e-10)
        for a in (f.FIXED, f.MERGE, f.BASE):
            self.assertLess(held[a][1], 1.0e-5)
        self.assertGreater(held[f.DELTA][1], 0.2)
        self.assertGreater(held[f.WEIGHT][1], 0.2)
        with self.assertRaises(ValueError):
            f.factors(w, np.ones((8, 2)))

    @skipUnless(shutil.which("g++"), "C++ compiler unavailable")
    def test_native(self):
        import numpy as np

        self.assertEqual(methods(t.runner.LOGIC), methods(t.runner.TOOLS))
        rng = np.random.default_rng(5348)
        x = rng.normal(size=(8, f.W)).astype("<f4")
        h = rng.normal(size=(8, 8)).astype("<f4")
        w = rng.normal(size=(f.W, 8)) / 45
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = executable(root)
            for a in (f.BASE, f.FIXED, f.READOUT, f.CHANGE):
                rank = f.SIZE[a]
                q = (
                    np.linalg.qr(rng.normal(size=(8, rank)))[0]
                    if a != f.BASE
                    else np.eye(8)
                )
                rows, mix = f.factors(w, q)
                raw = (
                    struct.pack("<ii", -9 if a in f.AFTER else -8, rank)
                    + rows.tobytes()
                    + mix.tobytes()
                )
                path = root / "bank"
                path.write_bytes(raw)
                actual = subprocess.check_output(
                    [exe, path], input=np.column_stack((x, h)).tobytes()
                )
                expanded = f.reconstruct(a, x.astype(float), h.astype(float), rows, mix)
                target = f.signal(expanded) - f.signal(h.astype(float))
                np.testing.assert_allclose(
                    np.frombuffer(actual, "<f8"), target, atol=1e-11
                )

    def test_jobs(self):
        self.assertIs(f.local, reference)
        self.assertIn(f.READY, tuple(report.milestones()))
        self.assertEqual(t.experiment().stage(t.CROSS).gain.BASE, f.BASE)
        self.assertEqual(
            t.experiment().evidence().Engine.generate.__globals__["binary"](11),
            t.runner.native(t.TOOLS).EXE,
        )
        for p in t.PANELS:
            tasks = list(t.jobs(p))
            self.assertEqual(
                [job.marker for job in tasks], [t.marker(p, a) for a in f.ORDER]
            )
            self.assertIn(t.parent.marker(p, t.parent.fit.RESET), tasks[0].requires)
            self.assertIn(t.parent.marker(p, t.parent.fit.FULL), tasks[0].requires)
            self.assertIn(f.READY, tasks[0].requires)
            self.assertIn(tasks[-1].marker, tuple(report.milestones()))
            for a, b in pairwise(tasks):
                self.assertIn(a.marker, b.requires)
            if p != t.TOOLS:
                self.assertEqual(
                    t.experiment().stage(p).runner.EXE,
                    t.runner.native(t.runner.LOGIC).EXE,
                )
        self.assertEqual(f.head(f.RESET), f.head(f.BASE))
