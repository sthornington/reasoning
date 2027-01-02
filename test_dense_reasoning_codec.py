import io
import unittest

import torch

import dense_reasoning_codec as c
import dense_reasoning_rank as rank


class Codec(unittest.TestCase):
    def test_planes(self):
        index = torch.arange(64, dtype=torch.uint8)
        for bits in (3, 4, 5, 6):
            x = (index % (1 << bits)).view(1, 64)
            packed = c.compress(x, bits)
            self.assertEqual(packed.numel(), 8 * bits)
            self.assertTrue(torch.equal(c.restore(packed), x))

    def test_matrix(self):
        x = torch.linspace(-1, 1, 64 * 515).view(-1, 64).bfloat16()
        x[1] = 0
        for bits in (3, 4, 5, 6):
            data = io.BytesIO()
            c.matrix(data, x, bits, True)
            self.assertEqual(data.tell(), 515 * (8 * bits + 2))
            data.seek(0)
            out = torch.empty_like(x)
            c.matrix(data, out, bits, False)
            self.assertTrue(torch.equal(out[1], x[1]))
            self.assertLess((out - x).abs().max(), 0.5 / (2 ** (bits - 1) - 1) + 0.004)
            with self.assertRaises(ValueError):
                c.matrix(data, out, bits, False)

    def test_triplet(self):
        from torch import nn

        def model():
            body = nn.Module()
            body.embed_tokens = nn.Embedding(10, 64)
            body.norm = nn.RMSNorm(64)
            b = nn.Module()
            body.layers = nn.ModuleList([b])
            b.input_layernorm = nn.RMSNorm(64)
            b.post_attention_layernorm = nn.RMSNorm(64)
            b.self_attn = nn.Module()
            for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(b.self_attn, k, nn.Linear(64, 64, bias=False))
            b.mlp = nn.Module()
            b.mlp.gate_proj = nn.Linear(64, 128, bias=False)
            b.mlp.up_proj = nn.Linear(64, 128, bias=False)
            b.mlp.down_proj = nn.Linear(128, 64, bias=False)
            return body.bfloat16()

        with torch.no_grad():
            original = model()
            out = model()
            order = torch.randperm(128).view(1, -1)
            sizes = []
            for bits in (c.MIXED, c.FLAT):
                data = io.BytesIO()
                n = c.transform(original, data, order, bits)
                sizes.append(data.tell())
                data.seek(0)
                self.assertEqual(c.transform(out, data), n)
                for x, y in zip(
                    c.ordered(original.layers[0].mlp),
                    c.ordered(out.layers[0].mlp),
                    strict=True,
                ):
                    for ids, precision in zip(order[0].chunk(2), bits, strict=True):
                        scale, value = c.codes(x[ids], precision)
                        expected = (
                            scale.float()
                            * (value.float() - ((1 << (precision - 1)) - 1))
                        ).bfloat16()
                        self.assertTrue(torch.equal(y[ids], expected))
            self.assertEqual(*sizes)
            with self.assertRaises(ValueError):
                c.transform(original, io.BytesIO(), order * 0, c.FLAT)

    def test_swap(self):
        v = torch.arange(4 * 3 * 4).reshape(4, 3, 4)
        hook = rank.swap(torch.tensor([1, 3]))
        (y,) = hook(None, (v,))
        self.assertTrue(torch.equal(y[:, :-1], v[:, :-1]))
        self.assertTrue(torch.equal(y[:, -1, ::2], v[:, -1, ::2]))
        self.assertTrue(torch.equal(y[:, -1, 1::2], v[[1, 0, 3, 2], -1, 1::2]))
        self.assertTrue(torch.equal(hook(None, (y,))[0], v))


class Projection(unittest.TestCase):
    def test_regularized_fit(self):
        import dense_reasoning_write as w

        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        g = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        y = torch.tensor([1.0, -1.0, 1.0])
        fit = w.solution(x, g, torch.eye(2), y)
        # Compare to explicit regression on vectorized outer products.
        j = torch.einsum("ni,nj->nij", g, x).reshape(3, 4)
        direct = torch.linalg.solve(j.T @ j + torch.eye(4) * w.RIDGE, j.T @ y)
        torch.testing.assert_close(fit.reshape(-1), direct)
        torch.testing.assert_close(w.solution(x, g, torch.eye(2), -y), -fit)

    def test_reversible_installation(self):
        import dense_reasoning_write as w

        weight = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
        saved = weight.clone()
        cols = torch.tensor([3, 1])
        proposal = -weight.index_select(1, cols)
        with self.assertRaises(RuntimeError), w.apply(weight, cols, proposal):
            self.assertTrue(torch.equal(weight[:, cols], proposal))
            self.assertTrue(torch.equal(weight[:, ::2], saved[:, ::2]))
            raise RuntimeError("interrupted trial")
        self.assertTrue(torch.equal(weight, saved))
        with (
            self.assertRaises(ValueError),
            w.apply(weight, torch.tensor([1, 1]), proposal),
        ):
            self.fail("duplicate column accepted")


class DeadlineControl(unittest.TestCase):
    def test_force_only_if_still_thinking(self):
        import dense_reasoning_close as close

        prefix = 7
        scores = torch.randn(3, 128)
        data = torch.ones((3, prefix + 743), dtype=torch.long)
        # The format example in the instructions already contains a closing token.
        data[:, 2] = close.CLOSE
        data[1, prefix + 40] = close.CLOSE
        data[2, prefix + 300] = 2
        proc = close.CloseAtLimit(prefix, 2)
        self.assertIs(proc(data[:, :-1], scores), scores)
        out = proc(data, scores)
        self.assertTrue(proc.seen)
        self.assertTrue(torch.equal(out[1:], scores[1:]))
        self.assertEqual(out[0].isfinite().sum().item(), 1)
        self.assertEqual(out[0].argmax().item(), close.CLOSE)
        self.assertTrue(scores.isfinite().all())

    def test_isolated_outputs(self):
        import dense_reasoning_close as close

        m = close.driver()
        self.assertNotEqual(m.DONE, close.live.DONE)
        for s in close.b.FORMS:
            self.assertNotEqual(
                m.trial(s).marker(close.b.LONG),
                close.live.trial(s).marker(close.b.LONG),
            )
