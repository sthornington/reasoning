import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import dense_three_subject_generation_report as r

m, f = r.m, r.f


class AppliedScoreTests(unittest.TestCase):
    def test_installation_and_controls(self):
        data = bytearray(924012)
        struct.pack_into("<i", data, f.f.POLICY, 13)
        rows = {
            a: struct.pack("<32f", *([i + 0.1] * 32)) for i, a in enumerate(f.EDITS)
        }
        result = f.install(bytes(data), rows)
        for a, v in result.items():
            self.assertEqual(len(v), 923884)
            self.assertEqual(v[-128:], rows[a])
            self.assertEqual(
                struct.unpack_from("<i", v, f.f.POLICY)[0], 19 if a == f.CURRENT else 18
            )
        with self.assertRaises(ValueError):
            f.install(bytes(data), dict.fromkeys(f.EDITS, rows[f.ONLY]))
        for k in (f.LOGIC, f.TOOLS):
            src = f.program(k)
            self.assertIn("selected=timing==13 ? locate() : lookup()", src)
            self.assertIn("if(j==2) keys[j].fill(0);", src)

    def test_jobs_and_restoration(self):
        for c in f.f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertIn(m.REF, jobs[0].requires)
            self.assertIn(m.old.trial.marker(c), jobs[0].requires)
            self.assertIn(m.old.sessions.engine.marker(c), jobs[7].requires)
            self.assertEqual(m.trial.marker(c), jobs[6].marker)
            self.assertEqual(m.sessions.engine.marker(c), jobs[13].marker)
            self.assertEqual(m.model.old.ROUTE, f.BASE)
            self.assertEqual(m.trial.stage(c).gain.head(f.BASE), f.f.head(c, f.f.JOINT))
            self.assertEqual(f.head(c, f.BASE), f.head(c, f.RESET))
            self.assertTrue(all(j.key.startswith("subject-map-full-") for j in jobs))
            self.assertTrue(
                set(r.milestones()).isdisjoint({j.marker for j in m.parent.jobs(c)})
            )

    def test_same_question_count(self):
        self.assertEqual(r.both({0, 1, 3, 5, 6}, 5), {0, 1})
        with self.assertRaises(ValueError):
            r.both({0, 10}, 5)
        answers = set(range(1536))
        out = r.by_layout(
            "full", answers, answers, answers, answers, [0, 0, 0, 0, 1, 1, 2, 2] * 192
        )
        self.assertEqual(len(out), 2)
        self.assertIn(
            "| full | Moved | 768 | 384 | 192 | 192 | 768 | 768 | 768 | 0 | 0 | 0 | 576 | 96 |",
            out,
        )

    @unittest.skipUnless(shutil.which("c++"), "native compiler unavailable")
    def test_native_selector_and_offline_features_agree(self):
        source = (
            """
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <iostream>
using namespace std;
void check(bool ok,const char*) { if(!ok) abort(); }
struct Test {
using Contact=array<float,4>;
using View=array<float,176>;
vector<Contact> u;
vector<View> cache[2];
int timing=0;
auto contacts()const{return u;}
"""
            + f.SELECTOR
            + """
};
int main(){
    int n;
    while(cin.read((char*)&n,4)){
        Test t;
        t.u.resize(n); t.cache[1].resize(n);
        cin.read((char*)t.u.data(),16*n);
        cin.read((char*)t.cache[1].data(),704*n);
        cin.read((char*)t.cue.data(),128);
        for(int k:{18,19}){
            t.timing=k;
            cout<<t.lookup()<<" ";
        }
    }
}
"""
        )
        rng = np.random.default_rng(3711)
        payload = bytearray()
        expected = []
        for n in [1, 2, 3, 16, 17, 18, 56, 442] * 3:
            u = rng.uniform(-1, 1, size=(1, n, 4)).astype("<f4")
            v = rng.normal(size=(1, n, 176)).astype("<f4")
            w = rng.normal(size=32).astype("<f4")
            payload.extend(
                struct.pack("<i", n) + u.tobytes() + v.tobytes() + w.tobytes()
            )
            for k in f.local.TIMINGS:
                x = f.local.features(v[:, :, 3:171:6], f.p.features(u)[:, :, 28:], k)
                expected.append(int((x.astype(float) @ w).argmax()))
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "test"
            subprocess.run(
                ["c++", "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                input=source.encode(),
                check=True,
            )
            output = subprocess.check_output([str(binary)], input=payload)
        self.assertEqual(list(map(int, output.split())), expected)
