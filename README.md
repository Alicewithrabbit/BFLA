# BFLA: Block-Filtered Long-Context Attention Mechanism

Block-Filtered Long-Context Attention is a training-free sparse **prefill**
operator. Compact indexing, query-tile sharing and Ratio-K block selection feed
an FA3-derived attention consumer over the original Q/K/V. The vLLM adapter
preserves native decoding.

## Core design

1. Map post-RoPE Q/K to compact index features and pool key features into block
   indices.
2. Aggregate query features over packed query/head tiles to select shared block
   supports.
3. Use length-adaptive Ratio-K budgets, with sink/local blocks included in the
   quota and protected tail queries retaining full causal support.
4. Read the selected original K/V blocks and evaluate per-row softmax attention.

Logical selection blocks are independent of physical KV pages. During chunked
prefill, compact indices grow with each request while attention reads the
framework's native KV cache directly.

## Two independently installable packages

| Package | Responsibility | Entry point |
|---|---|---|
| [operator/](operator/) → `bfla` | Features, pooling, selection, planning and CUDA attention | `BFLAPrefillPlan` |
| [vllm-integration/](vllm-integration/) → `bfla-vllm` | Native KV binding, TP collectives, request state and optional graphs | `bfla_vllm.register` |

```sh
python -m pip install ./operator
# Optional vLLM integration:
python -m pip install ./vllm-integration
```

Use a compatible PyTorch/CUDA environment with Triton, NVCC, Ninja and a C++ compiler.
Optional dependencies: `pip install './operator[cuda]'`. CUDA extensions compile
on first use from packaged sources and headers into PyTorch's extension cache.

## Explicit plan/run API

```python
from bfla import BFLAConfig, HeadLayout, BFLAPrefillPlan, supports

# q: [sum(query_lengths), local_Hq, D]
# k/v: [sum(kv_lengths), local_Hkv, D], original BF16 tensors
heads = HeadLayout.create(hq=24, hkv=4, d=256)
config = BFLAConfig()  # ratio1/3, K2K..32K, DI128/FP8, block64, M128, tail8
supports(heads, config, device_capability=(9, 0),
         request_lengths=(4096, 8192)).require()
plan = BFLAPrefillPlan(q, k, v, 256**-0.5,
    request_lengths=(4096, 8192), head_layout=heads, config=config)
result = plan.run(q, k, v)  # or run(..., out=caller_output)
```

Native paged caches can be bound directly using `kv_page_table` and
`bind_paged_kv`. See [INTERFACE.md](INTERFACE.md) for tensor layouts, TP reduction,
plan reuse and CUDA Graph capture.

## Supported configurations

| Property | Support |
|---|---|
| Device / query dtype | SM90, BF16; SM90a compilation target |
| Head geometry | D256/global GQA ratios 6, 8 and 12; D512/global ratio 4 |
| D512 local heads | (Hq,Hkv) = (8,2), (4,1), (2,1) |
| Requests | B ≥ 1, ragged lengths |
| Prefix/extend | D256/D512 explicit query/KV/full-prompt lengths |
| Native paged KV | BF16 strided K/V views; packed NVFP4 for D256/G8 |
| Semantics | Causal, no soft cap/custom mask; original per-row softmax |
| Index configuration | DI64/128/256; FP8/BF16; block64/128/256; M128/256/512 |
| Per-request capacity | Up to 1,000,000 visible KV tokens, 16,384 candidate blocks and 2,048 selected blocks |

Default sink/local behavior is 256 tokens and four aligned 128-token local
windows. `short_full_threshold=2048` is independent of `k_min`; tail protection
uses eight logical M128 tiles independently of query-sharing size.
`k_max=None` removes the policy cap within the selector's capacity.
`supports` checks joint configuration/shape constraints. Tensor alignment/layout
are checked at preparation, and rebound buffers at run.

## vLLM integration

The vLLM 0.31 adapter supports fresh and chunked prefill, native prefix-cache
hits and mixed prefill/decode batches. The [integration guide](vllm-integration/README.md)
covers backend selection, alias KV and Qwen3.8-Flash-Next with native QSA decoding.

## Serving configuration

| Setting | Value |
| --- | --- |
| vLLM version | 0.31 |
| Tensor parallelism | 2 |
| Chunked prefill | Enabled |
| `max_num_batched_tokens` | 16,384 tokens per scheduler step across all requests |
| BFLA selection budget | Ratio-K of 1/3, minimum 2,048 and maximum 32,768 tokens |

## Evaluation with a 1M-token context window

We evaluated Qwen3.8-Flash-Next-FP8 on two NVIDIA H200 GPUs with 4× YaRN scaling and a 1,000,000-token context window. All runs used native QSA decoding.

### LongBench-v2

BFLA achieved a **2.50× speedup in mean time to first token (TTFT)** over dense FA3 and answered one more question correctly. Across all three prefill methods, accuracy differed by only two questions.

| Prefill method | Accuracy             | Mean TTFT (s) | Mean E2E (s) |
| -------------- | -------------------- | ------------- | ------------ |
| Dense (FA3)    | 57.85% (291/503)     | 18.557        | 21.156       |
| QSA            | **58.25% (293/503)** | 7.491         | 10.480       |
| BFLA           | 58.05% (292/503)     | **7.432**     | **10.193**   |

We used the official zero-shot, non-CoT prompt for all 503 questions, with batch size 1, automatic prefix caching (APC) disabled, greedy decoding, thinking disabled, and a 2,048-token output limit. For the 33 prompts exceeding 997,952 input tokens, we kept the beginning and end.

### DeepSWE 1.1

With APC enabled and up to four tasks running concurrently, QSA solved 66 of 113 tasks and BFLA solved 65. For both methods, mini-SWE-agent ran once per task with external network access disabled. The verifier applied each committed patch in a clean container. A task counted as solved if all required tests passed.

| Metric                         | QSA        | BFLA        |
| ------------------------------ | ---------: | ----------: |
| Tasks solved                   | **66/113** | 65/113      |
| Pass@1                         | **58.41%** | 57.52%      |
| Mean model calls per task      | 139.1      | **135.6**   |
| Mean output tokens per task    | 132,276    | **124,012** |
| Mean thinking tokens per task  | 81,508     | **75,656**  |
| Mean agent time per task (min) | 59.1       | **56.4**    |

Agent time includes model calls, tool execution, and waiting. Qwen reports **58.7%** for Flash-Next with mini-SWE-agent and a 256K context window. [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#benchmark-results)

### Terminal Bench 2.1

With APC enabled and up to four tasks running concurrently, BFLA passed **78 of 89 tasks (87.64% pass@1)**, three more than QSA. Each method ran Claude Code once per task with a 250-turn limit. WebSearch and direct reads of images and PDFs were disabled.

| Metric                             |    QSA |       BFLA |
| ---------------------------------- | -----: | ---------: |
| Tasks solved                       |  75/89 |  **78/89** |
| Pass@1                             | 84.27% | **87.64%** |
| Mean model calls per task          |   64.6 |   **57.4** |
| Mean output tokens per task        | 78,078 | **74,554** |
| Mean thinking tokens per task      | 74,125 | **53,153** |
| Mean agent time per task (min)     |   30.7 |   **26.2** |

Model calls and token counts include the main agent and its subagents. The difference in mean thinking length was concentrated in `code-from-image`, which both methods solved. QSA used nine subagents on this task, while BFLA used only the main agent. Across the other 88 tasks, QSA and BFLA averaged 52,910 and 53,422 thinking tokens per task, respectively.

Artificial Analysis reports **86.1%** for Qwen3.8-Flash-Next on Terminal Bench 2.1 with the Terminus 2 harness. [**Benchmark results**](https://artificialanalysis.ai/evaluations/terminalbench-2-1)

## Comparison with Native Dense Prefill

We evaluated Qwen3.8-27B in BF16 on two NVIDIA H200 GPUs with a 262,144-token context window. Both methods used native decoding with automatic prefix caching (APC) enabled.

### Terminal Bench 2.1 on Qwen3.8-27B

BFLA solved two more tasks than dense FA3 in each run, achieving **74.16% pass@1 (66/89)** in the first run and **76.40% (68/89)** in the second. Mean agent time per task was **13.5% lower** with BFLA than with dense FA3 in the first run (23.1 vs. 26.8 minutes) and **16.5% lower** in the second (23.6 vs. 28.3 minutes).

Both methods used Claude Code with thinking enabled and a 250-turn limit. WebSearch and direct reads of images and PDFs were disabled.

| Metric | Dense (FA3) · Run 1 | BFLA · Run 1 | Dense (FA3) · Run 2 | BFLA · Run 2 |
| :--- | ---: | ---: | ---: | ---: |
| Tasks solved | 64/89 | **66/89** | 66/89 | **68/89** |
| Pass@1 | 71.91% | **74.16%** | 74.16% | **76.40%** |
| Mean model calls per task | 44.0 | **38.3** | **38.2** | 38.6 |
| Mean output tokens per task | **67,249** | 67,265 | **65,602** | 71,131 |
| Mean thinking tokens per task | **53,151** | 55,678 | **53,675** | 57,980 |
| Mean agent time per task (min) | 26.8 | **23.1** | 28.3 | **23.6** |

Agent time includes model calls, tool execution, and waiting.

Qwen reports **73.0%** on Terminal Bench 2.1 with the Terminus harness. [**Qwen model card**](https://huggingface.co/Qwen/Qwen3.8-27B#benchmark-results)

For RULER, InfiniteBench, and operator-level latency comparisons, see the [BFLA paper](https://arxiv.org/abs/2605.12193).

## Documentation

- [Operator API and state ownership](INTERFACE.md)
- [Build instructions](operator/BUILD.md)
- [vLLM integration](vllm-integration/README.md)
- [Upstream components and licenses](operator/UPSTREAM.md)

## License

BFLA's original code is copyright 2026 Chong WU and licensed under
[Apache-2.0](LICENSE.md). Third-party code retains the terms listed in the
[operator attributions](operator/UPSTREAM.md) and [adapter notice](vllm-integration/NOTICE.md).

## Citation

If you use BFLA in your research, please cite:

```bibtex
@misc{wu2026bflablockfilteredlongcontextattention,
      title={BFLA: Block-Filtered Long-Context Attention Mechanism},
      author={Chong Wu and Brian K Chen and Chuxu Song and Shezheng Song and Zhenan Feng and Renjie Xu and Houwang Zhang and Jiawang Cao and Maolin Che and Wenbo Zhu and Hong Yan},
      year={2026},
      eprint={2605.12193},
      archivePrefix={arXiv},
      primaryClass={eess.SP},
      url={https://arxiv.org/abs/2605.12193},
}
```
