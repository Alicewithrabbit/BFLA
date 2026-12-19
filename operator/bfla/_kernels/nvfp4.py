# SPDX-FileCopyrightText: 2026 Chong WU
# SPDX-License-Identifier: Apache-2.0
"""D256 paged NVFP4 reads for the indexer and the block64 attention consumer."""
import triton as tr
import triton.language as tl


@tr.jit
def _unpack(row, valid, dim):
    # A D256 row stores 128 E2M1 bytes followed by 16 E4M3 block scales.
    packed = tl.load(row + dim // 2, valid, other=0)
    scale = tl.load(row + 128 + dim // 16, valid, other=0)
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    nibble = (packed >> ((dim & 1) * 4)) & 15
    code = nibble & 7
    magnitude = tl.where(code < 4, code * 0.5,
                         tl.where(code < 6, 2.0, 4.0) * (1.0 + 0.5 * (code & 1)))
    return (tl.where(nibble >= 8, -magnitude, magnitude) * scale).to(tl.bfloat16)


@tr.jit(do_not_specialize=['start', 'n'])
def _read(K, Table, Out, start, n, H: tl.constexpr, PAGE: tl.constexpr,
          PS: tl.constexpr, TS: tl.constexpr, HS: tl.constexpr):
    rel = tl.program_id(0) * 8 + tl.arange(0, 8)
    head = tl.program_id(1)
    tok = start + rel
    physical = tl.load(Table + tok // PAGE, rel < n, other=0).to(tl.int64)
    offset = physical * PS + (tok % PAGE) * TS + head * HS
    dim = tl.arange(0, 256)[None, :]
    key = _unpack(K + offset[:, None], (rel < n)[:, None], dim)
    tl.store(Out + (rel * H + head)[:, None] * 256 + dim, key, (rel < n)[:, None])


def read_key_window(key, table, start, end, out):
    n = end - start
    _read[(tr.cdiv(n, 8), key.shape[2])](key, table, out, start, n, key.shape[2],
                                          key.shape[1], *key.stride()[:3])
    return out[:n]


@tr.jit(do_not_specialize=['tiles', 'table_width', 'nrows'])
def _attention(Q, K, V, Out, Lse, CSR, Ids, Table, Used, CuQ, CuTiles,
               tiles, table_width, nrows, scale, H: tl.constexpr, PAGE: tl.constexpr,
               QS: tl.constexpr, QH: tl.constexpr, KPS: tl.constexpr, KTS: tl.constexpr,
               KHS: tl.constexpr, VPS: tl.constexpr, VTS: tl.constexpr, VHS: tl.constexpr,
               BM: tl.constexpr):
    segment, head = tl.program_id(1), tl.program_id(2)
    start = tl.load(CuQ + segment)
    count = tl.load(CuQ + segment + 1) - start
    packed_start = tl.program_id(0) * BM
    if packed_start >= count * 8:
        return
    packed = packed_start + tl.arange(0, BM)
    row = packed // 8
    query_head = head * 8 + packed % 8
    query_row = (start + row).to(tl.int64)
    d = tl.arange(0, 256)
    query = tl.load(Q + (query_row * QS + query_head * QH)[:, None] + d[None, :],
                    (row < count)[:, None], other=0)
    visible = tl.load(Used + segment)
    pos = visible - count + row
    tile = head * tiles + tl.load(CuTiles + segment) + packed_start // 128
    first = tl.load(CSR + tile)
    end = tl.load(CSR + tile + 1)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    total = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, 256), 0., tl.float32)
    for slot in range(first, end):
        token = tl.load(Ids + slot) * 64 + tl.arange(0, 64)
        valid = token < visible
        page = tl.load(Table + segment * table_width + token // PAGE,
                       valid, other=0).to(tl.int64)
        kin = K + (page * KPS + (token % PAGE) * KTS + head * KHS)[:, None]
        vin = V + (page * VPS + (token % PAGE) * VTS + head * VHS)[:, None]
        key = _unpack(kin, valid[:, None], d[None, :])
        value = _unpack(vin, valid[:, None], d[None, :])
        logits = tl.dot(query, tl.trans(key)) * (scale * 1.4426950408889634)
        logits = tl.where(valid[None, :] & (token[None, :] <= pos[:, None]),
                          logits, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(logits, axis=1))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        carry = tl.exp2(maximum - safe_max)
        weight = tl.exp2(logits - safe_max[:, None])
        acc = acc * carry[:, None] + tl.dot(weight.to(tl.bfloat16), value)
        total = total * carry + tl.sum(weight, axis=1)
        maximum = new_max
    output = acc / total[:, None]
    tl.store(Out + (query_row * H + query_head)[:, None] * 256 + d[None, :],
             output.to(tl.bfloat16), (row < count)[:, None])
    tl.store(Lse + query_head.to(tl.int64) * nrows + query_row,
             (maximum + tl.log2(total)) * 0.6931471805599453, row < count)


def attention(q, k, v, out, lse, csr, ids, table, used, cu_q, cu_tiles,
              tiles, max_rows, scale):
    rows_per_program = 32
    grid = (tr.cdiv(max_rows * 8, rows_per_program), used.numel(), k.shape[2])
    _attention[grid](q, k, v, out, lse, csr, ids, table, used, cu_q, cu_tiles,
                     tiles, table.shape[1], q.shape[0], scale, q.shape[1], k.shape[1],
                     *q.stride()[:2], *k.stride()[:3], *v.stride()[:3], rows_per_program)
