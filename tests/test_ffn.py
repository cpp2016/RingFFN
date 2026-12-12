import unittest

import torch
import torch.nn.functional as F

from src.ringffn.ffn import (
    DenseSwiGLU,
    LowRankSwiGLU,
    RandomRingSwiGLU,
    RingSwiGLU,
    ring_window_indices,
)
from src.ringffn.model import ModelConfig, RingFFNModel
from src.ringffn.ffn import FFNSpec


class WindowTests(unittest.TestCase):
    def test_wraparound_and_block(self):
        self.assertEqual(
            ring_window_indices(8, 8, 4, 1)[-1].tolist(), [7, 0, 1, 2]
        )
        self.assertEqual(
            ring_window_indices(8, 8, 4, 2)[-1].tolist(), [6, 7, 0, 1]
        )

    def test_target_parameter_counts(self):
        self.assertEqual(DenseSwiGLU(768, 1152).num_parameters(), 2_654_208)
        self.assertEqual(RingSwiGLU(768, 3072, 384, 192).num_parameters(), 2_654_208)
        self.assertEqual(RingSwiGLU(768, 3072, 384, 1).num_parameters(), 2_654_208)
        self.assertEqual(RandomRingSwiGLU(768, 3072, 384, 7).num_parameters(), 2_654_208)
        self.assertEqual(LowRankSwiGLU(768, 3072, 232).num_parameters(), 2_672_640)


class RingGradientTests(unittest.TestCase):
    def _check(self, ffn, d_in, d_out, n):
        torch.manual_seed(7)
        x = torch.randn(3, d_in, requires_grad=True)
        y = ffn(x)
        dense = torch.zeros(d_out, d_in)
        dense[torch.arange(d_out)[:, None], ffn.gate_idx] = ffn.gate_weight
        dense_up = torch.zeros(d_out, d_in)
        dense_up[torch.arange(d_out)[:, None], ffn.gate_idx] = ffn.up_weight
        dense_down = torch.zeros(d_in, d_out)
        dense_down[torch.arange(d_in)[:, None], ffn.down_idx] = ffn.down_weight
        expected = F.linear(F.silu(x @ dense.T) * (x @ dense_up.T), dense_down)
        torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-5)
        grad = torch.randn_like(y)
        torch.testing.assert_close(
            torch.autograd.grad(y, x, grad, retain_graph=True)[0],
            torch.autograd.grad(expected, x, grad, retain_graph=True)[0],
            atol=1e-5,
            rtol=1e-5,
        )
        for parameter, reference, idx in (
            (ffn.gate_weight, dense, ffn.gate_idx),
            (ffn.up_weight, dense_up, ffn.gate_idx),
            (ffn.down_weight, dense_down, ffn.down_idx),
        ):
            actual_grad = torch.autograd.grad(y, parameter, grad, retain_graph=True)[0]
            reference_grad = torch.autograd.grad(
                expected, reference, grad, retain_graph=True
            )[0]
            selected = reference_grad[torch.arange(reference.shape[0])[:, None], idx]
            torch.testing.assert_close(actual_grad, selected, atol=1e-5, rtol=1e-5)

    def test_row_block_random_up_down(self):
        for d_in, d_out in ((8, 32), (32, 8)):
            for ffn in (
                RingSwiGLU(d_in, d_out, 4, 1),
                RingSwiGLU(d_in, d_out, 4, 2),
                RandomRingSwiGLU(d_in, d_out, 4, 11),
            ):
                self._check(ffn, d_in, d_out, 4)


class ModelTests(unittest.TestCase):
    def test_equal_total_parameters(self):
        counts = []
        for spec in (
            FFNSpec(kind="dense", d_ff=1152),
            FFNSpec(kind="ring_row", d_ff=3072, window=384, step=1),
            FFNSpec(kind="ring_block", d_ff=3072, window=384, step=192),
        ):
            model = RingFFNModel(
                ModelConfig(
                    vocab_size=32_000,
                    d_model=768,
                    n_layers=12,
                    n_heads=12,
                    max_seq_len=1024,
                    ffn=spec,
                )
            )
            counts.append(model.num_parameters())
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[1], counts[2])

    def test_forward_backward(self):
        model = RingFFNModel(
            ModelConfig(
                vocab_size=128,
                d_model=64,
                n_layers=2,
                n_heads=4,
                max_seq_len=32,
                ffn=FFNSpec(kind="ring_block", d_ff=256, window=32, step=16),
            )
        )
        ids = torch.randint(0, 128, (2, 32))
        _, loss = model(ids, ids)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
