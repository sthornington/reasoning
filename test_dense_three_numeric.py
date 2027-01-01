import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import dense_three_numeric_report as r
from skills_probe import digest

m, f, fit = r.m, r.f, r.fit

CPP = (
    """
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>
using namespace std;
void check(bool ok,const char*) { if(!ok) abort(); }
struct Reader {
    using Contact=array<float,4>;
    vector<Contact> u;
    vector<array<float,176>> cache[2];
    vector<array<float,5>> scores;
    int timing=26;
    const auto &contacts() const {return u;}
"""
    + f.LOOKUP
    + """
};
int main() {
    int n;
    while(cin.read((char*)&n,4)) {
        Reader t;
        t.u.resize(n);
        t.cache[1].resize(n);
        cin.read((char*)t.u.data(),16*n);
        for(auto &v:t.cache[1]) {
            float temp[28];
            cin.read((char*)temp,112);
            for(int i=0;i<28;i++) v[i*6+3]=temp[i];
        }
        cin.read((char*)t.fields.data(),480);
        if(!cin) return 2;
        t.pin();
        cout<<t.pinned[0]<<" "<<t.pinned[1]<<'\\n';
    }
}
"""
)


def compile_reader(folder):
    binary = Path(folder) / "reader"
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(binary)],
        input=CPP.encode(),
        check=True,
    )
    return binary


def run(binary, payload):
    return [
        list(map(int, line.split()))
        for line in subprocess.check_output([str(binary)], input=payload).splitlines()
    ]


def replay(c):
    import numpy as np

    from route_revision import report_identifiers

    with report_identifiers(), tempfile.TemporaryDirectory() as folder:
        binary = compile_reader(folder)
        doc = fit.checked(c)
        cap = fit.cap
        raw = np.fromfile(
            cap.checked(c), dtype="<f4", count=cap.N * (cap.SIZE // 4)
        ).reshape(cap.N, -1)
        u = raw[:, 18 : cap.cap.SIZE // 4].reshape(cap.N, 512, 4)
        loc = raw[:, cap.cap.SIZE // 4 :].reshape(cap.N, 512, 28)
        for a in fit.ARMS:
            w = f.head(c, a).read_bytes()[-480:]
            payload = bytearray()
            for i, seq in enumerate(cap.inputs()[fit.TRAIN :], fit.TRAIN):
                n = len(seq) - 2
                payload.extend(
                    struct.pack("<i", n) + u[i, :n].tobytes() + loc[i, :n].tobytes() + w
                )
            if digest(run(binary, payload)) != doc["predictions"][a]:
                raise ValueError("Native and fitted coordinates disagree")
            print("Reproduced 768 pairs", a, flush=True)


class NumericTests(unittest.TestCase):
    def test_fields(self):
        enc = str
        fields = fit.labels(
            enc,
            {"user": "Is this below 3.4?"},
            " card 245. card 123. 3.4?\n 3.1. Event",
            "YES 123 3.1",
        )
        self.assertEqual(fields, [16, 21, 27, 6])
        with self.assertRaises(ValueError):
            fit.labels(
                enc,
                {"user": "Is this below 3.4?"},
                " card 123. card 123. 3.4?\n 3.1. Event",
                "YES 123 3.1",
            )

    def test_install(self):
        data = bytearray(924012)
        struct.pack_into("<i", data, f.f.POLICY, 22)
        rows = {a: struct.pack("<120f", *range(120)) for a in fit.ARMS}
        actual = f.install(bytes(data), rows)
        self.assertEqual(len(actual[f.BOTH]), 901964)
        self.assertEqual(len(actual[f.FREEZE]), len(data))
        self.assertEqual(len(actual[f.VALUE]), 912988)
        self.assertEqual(actual[f.CARD][-240:], rows[f.BOTH][:240])
        self.assertEqual(actual[f.VALUE][-240:], rows[f.BOTH][240:])
        with self.assertRaises(ValueError):
            f.install(bytes(data), {})
        for k in f.KINDS:
            s = f.program(k)
            self.assertIn("if(timing>=25) pin();", s)
            self.assertIn("return pinned[j/4]", s)
            self.assertIn("gate_write ? 22 : 13", s)

    def test_guard(self):
        v = {k: [([1, 2], "A")] for k in f.ORDER}
        m.validate(v)
        v[f.VALUE] = [([3, 2], "B")]
        with self.assertRaises(ValueError):
            m.validate(v)
        v[f.BOTH] = v[f.VALUE]
        m.validate(v)
        v[f.CARD] = v[f.VALUE]
        with self.assertRaises(ValueError):
            m.validate(v)
        for c in f.f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 23)
            self.assertEqual(jobs[9].marker, m.trial.marker(c))
            self.assertEqual(jobs[19].marker, m.sessions.engine.marker(c))
            self.assertIn(m.old.sessions.engine.marker(c), jobs[10].requires)
            self.assertIn(fit.marker(c), f.job(c).requires)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
    def test_native(self):
        import numpy as np

        rng = np.random.default_rng(9021)
        expected = []
        payload = bytearray()
        for n in (1, 2, 3, 4, 7, 21, 22, 23, 35, 300, 511):
            contacts = rng.uniform(-1, 1, size=(1, 512, 4)).astype("<f4")
            loc = rng.normal(size=(1, 512, 28)).astype("<f4")
            loc[:, n:] = 0
            contacts[:, n:] = 0
            w = rng.normal(size=(2, 60)).astype("<f4")
            x = fit.features(loc, contacts, np.asarray([n]))
            expected.append((x[0, :n].astype(float) @ w.T).argmax(axis=0).tolist())
            payload.extend(
                struct.pack("<i", n)
                + contacts[0, :n].tobytes()
                + loc[0, :n].tobytes()
                + w.tobytes()
            )
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(run(compile_reader(folder), payload), expected)


if __name__ == "__main__":
    import sys

    replay(sys.argv[1])
