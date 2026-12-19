# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from unittest.mock import patch

try:
    import torch
    import triton
except ImportError:
    torch = None


def decode_rows(rows):
    """Independent E2M1 lookup, followed by one E4M3 scale per 16 channels."""
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=rows.device)
    pairs = rows[..., :128]
    codes = torch.stack([pairs & 15, pairs >> 4], dim=-1).flatten(-2)
    scale = rows[..., 128:].contiguous().view(torch.float8_e4m3fn).float()
    return (levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
            * scale.repeat_interleave(16, -1)).bfloat16()


@unittest.skipIf(torch is None, 'requires torch and triton')
class PagedNVFP4(unittest.TestCase):
    def setUp(self):
        if os.environ.get('TRITON_INTERPRET') == '1':
            self.device = 'cpu'
            # Triton 3.7 passes BF16 bit patterns to NumPy matmul as integers.
            import triton.language as tl
            from triton.runtime.interpreter import InterpreterBuilder
            original_dot = InterpreterBuilder.create_dot

            def dot(builder, a, b, *args):
                if a.dtype == b.dtype == tl.bfloat16:
                    a = builder.create_fp_to_fp(a, tl.float32, None)
                    b = builder.create_fp_to_fp(b, tl.float32, None)
                return original_dot(builder, a, b, *args)

            mocked_dot = patch.object(InterpreterBuilder, 'create_dot', dot)
            mocked_dot.start()
            self.addCleanup(mocked_dot.stop)
        elif torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
            self.device = 'cuda'
        else:
            self.skipTest('requires SM90 or the Triton CPU interpreter')
        self.gen = torch.Generator(device=self.device).manual_seed(789)

    def cache(self, page):
        visible = (90, 101)
        width = (max(visible) + page - 1) // page
        table = torch.randperm(2 * width, device=self.device, generator=self.gen).int().view(2, width)
        raw = torch.randint(256, (2 * width, 2, page, 288), device=self.device,
                            dtype=torch.uint8, generator=self.gen).transpose(1, 2)
        k, v = raw.split(144, -1)
        for tensor in (k, v):
            tensor[..., 128:].remainder_(57)
            for i, n in enumerate(visible):
                pos = torch.arange(n, width * page, device=self.device)
                tensor[table[i, pos // page].long(), pos % page, :, 128:] = 127
        return k, v, table, visible

    def test_key_window_across_physical_pages(self):
        from bfla._kernels.nvfp4 import read_key_window
        k, _, table, _ = self.cache(16)
        pos = torch.arange(13, 83, device=self.device)
        expected = decode_rows(k[table[1, pos // 16].long(), pos % 16])
        out = torch.empty_like(expected)
        actual = read_key_window(k, table[1], 13, 83, out)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_selected_attention_and_lse(self):
        from bfla._kernels.nvfp4 import attention
        for page in (16, 64, 784):
            with self.subTest(page=page):
                k, v, table, visible = self.cache(page)
                lengths = (19, 7)
                q = torch.randn(sum(lengths), 16, 256, device=self.device,
                                generator=self.gen).bfloat16()
                out = torch.full_like(q, float('nan'))
                lse = torch.full((16, len(q)), float('nan'), device=self.device)
                # Three tiles, with different support on each KV head.
                lists = ((0, 1), (1,), (0,), (0,), (0, 1), (1,))
                csr = [0]
                for ids in lists:
                    csr.append(csr[-1] + len(ids))
                def i32(seq):
                    return torch.tensor(seq, device=self.device, dtype=torch.int32)
                attention(q, k, v, out, lse, i32(csr), i32(sum(lists, ())), table,
                          i32(visible), i32([0, 19, 26]), i32([0, 2, 3]), 3, 19, 256**-.5)
                for i, n in enumerate(visible):
                    pos = torch.arange(n, device=self.device)
                    key = decode_rows(k[table[i, pos // page].long(), pos % page]).float()
                    value = decode_rows(v[table[i, pos // page].long(), pos % page]).float()
                    for row in range(lengths[i]):
                        offset = sum(lengths[:i]) + row
                        for head in range(2):
                            hs = slice(8 * head, 8 * head + 8)
                            tile = head * 3 + (0 if i == 0 else 2) + row // 16
                            index = torch.isin(pos // 64, i32(lists[tile]).long())
                            index &= pos <= n - lengths[i] + row
                            logits = q[offset, hs].float() @ key[index, head].T / 16
                            expected = logits.softmax(-1) @ value[index, head]
                            torch.testing.assert_close(out[offset, hs].float(), expected,
                                                       atol=.025, rtol=.02)
                            torch.testing.assert_close(lse[hs, offset], logits.logsumexp(-1),
                                                       atol=.003, rtol=.001)

    def test_complete_plan_against_bf16_pages(self):
        if self.device != 'cuda':
            self.skipTest('the complete plan requires native CUDA extensions')
        from bfla import BFLAPrefillPlan, HeadLayout, IndexPoolState
        heads = HeadLayout.create(16, 2, 256)
        page, width = 784, 6
        table = torch.randperm(2 * width, device=self.device, generator=self.gen).int().view(2, width)
        raw = torch.randint(256, (2 * width, 2, page, 288), device=self.device,
                            dtype=torch.uint8, generator=self.gen).transpose(1, 2)
        k, v = raw.split(144, -1)
        for x in (k, v):
            x[..., 128:].remainder_(57)
        dk, dv = decode_rows(k).contiguous(), decode_rows(v).contiguous()
        states = [IndexPoolState(), IndexPoolState()]
        for lengths, visible in [((49, 65), (4097, 3401)), ((31, 63), (4128, 3464))]:
            q = torch.randn(sum(lengths), 16, 256, device=self.device,
                            generator=self.gen).bfloat16()
            kwargs = dict(head_layout=heads, kv_page_table=table, request_lengths=lengths,
                          kv_lengths=visible, prompt_lengths=(8192, 8192))
            packed = BFLAPrefillPlan(q, k, v, 1/16, kv_format='nvfp4', **kwargs)
            reference = BFLAPrefillPlan(q, dk, dv, 1/16, **kwargs)
            actual = packed.run(q, k, v, key_states=states)
            expected = reference.run(q, dk, dv)
            self.assertTrue(any(g.count < g.size for g in packed.spec.groups))
            self.assertEqual([s.filled for s in states], list(visible))
            if visible[0] == 4128:
                self.assertEqual(packed.last_key_refresh_rows, (32, 72))
            torch.testing.assert_close(packed.csr, reference.csr, atol=0, rtol=0)
            torch.testing.assert_close(packed.ids, reference.ids, atol=0, rtol=0)
            torch.testing.assert_close(actual, expected, atol=.025, rtol=.02)
