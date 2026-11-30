# What I learned writing an LLM inference runtime in 1,000 lines of C++

nanollm runs Qwen2.5-0.5B-Instruct on a laptop CPU with no dependencies: no PyTorch, no BLAS, no tokenizer library. The whole runtime is one C++17 file of about a thousand lines. It loads the weights, tokenizes the prompt, runs the transformer, keeps a KV cache, and samples the next token.

I built it to understand every layer of an inference stack instead of wrapping one: the attention path, how the KV cache is laid out, how a model graph turns into matrix multiplications, and what the tokenizer actually does. Those are the same layers that show up in vLLM, where I also send pull requests.

This post covers two parts of it: checking that the math matches HuggingFace exactly, and taking decode speed from 2.3 to 23 tokens per second on an Apple M2.

## The pieces

A decoder-only model like Qwen2.5 needs surprisingly few parts at inference time:

- a byte-level BPE tokenizer (Qwen's vocabulary, GPT-2 style byte mapping)
- the weights, which I store in a custom `.nnlm` file and `mmap` at startup
- per layer: RMSNorm, attention with rotary position embeddings, and a SwiGLU MLP
- a KV cache, so each new token only attends to stored keys and values instead of recomputing the whole prompt
- a sampler (greedy, temperature, top-p)

Prefill and decode share one `forward()` function. Prefill pushes all prompt tokens through at once and fills the cache; decode pushes one token at a time and appends to it. In interactive chat the cache survives across turns, so a follow-up question does not re-process the conversation so far.

The weight file is deliberately boring: a little-endian header, a directory of tensors with absolute offsets, and 16-byte aligned data. `export.py` converts HuggingFace safetensors to this format with numpy only. It parses the safetensors header by hand, so the export step does not need torch either. Because the file is mapped straight into memory, loading copies nothing.

## Correctness first: a golden test against HuggingFace

An inference runtime can be wrong in ways that still produce fluent English, so nanollm has a golden test. `tests/golden.sh` tokenizes a prompt with HuggingFace's tokenizer, then feeds the same token ids to HuggingFace transformers in F32 and to nanollm with `--forward`, which dumps the full logits at the last position. The test passes only if both pick the same argmax token and every logit differs by less than 0.05. (It checks the forward pass, not nanollm's own tokenizer.) The F32 path currently passes with a maximum difference of 6.9e-5.

The bug class this test exists for is rotary position embeddings. There are two common conventions. GPT-J style rotates interleaved pairs of dimensions (0 with 1, 2 with 3). The NeoX convention, which HuggingFace uses for Qwen, pairs the first half of the head dimension with the second half:

```cpp
for (int i = 0; i < half; i++) {
    float freq = std::pow(theta, -2.0f * i / head_dim);
    float ang = (base_pos + t) * freq;
    float cs = std::cos(ang), sn = std::sin(ang);
    float x1 = qh[i], x2 = qh[i + half];
    qh[i]        = x1 * cs - x2 * sn;
    qh[i + half] = x2 * cs + x1 * sn;
}
```

Use the wrong pairing and the model still generates plausible-looking text, just not the text the real model would produce. Reading the output would not catch that. Comparing logits does.

Grouped-query attention is the other detail worth getting exactly right. Qwen2.5-0.5B has 14 query heads but only 2 key/value heads, so query head `h` reads KV head `h / 7`. The KV cache only stores the 2 KV heads, which makes it 7 times smaller than a full multi-head cache would be.

## Making decode fast, in the order the fixes happened

All numbers are Qwen2.5-0.5B-Instruct on an Apple M2 (4 performance cores). `tests/eval_ppl.sh` reproduces the final F32 and INT8 results; the earlier steps were measured on versions of the code that no longer exist.

**1. Naive single-threaded decode: 2.3 tok/s.** My matmul was parallelized over rows of the input, which is the obvious choice for prefill. During decode there is exactly one row (`M = 1`), so there was nothing to split.

**2. Split over output columns when `M <= 2`: 4.9 tok/s.** For decode the work is a matrix-vector product, so the parallel dimension has to be the output features:

```cpp
if (M <= 2) {
    parallel_for((size_t)N, [&](size_t lo, size_t hi) {
        for (size_t n = lo; n < hi; n++) { /* dot(A[m], W[n]) for each m */ }
    });
    return;
}
```

Each output element is still computed by exactly one thread, so results are identical regardless of thread count.

**3. Lower the threshold for spawning threads: 9.4 tok/s.** Mid-sized projections had been running on one thread because they fell under the cutoff.

**4. INT8 weights with a NEON kernel: 23.0 tok/s.** Per-channel symmetric INT8 quantization halves the bytes read per token compared to F32, and decode on a CPU is mostly limited by memory bandwidth. So INT8 should be faster. On the plain scalar loop, it was not: converting each `int8` to `float` one element at a time stopped the compiler from vectorizing the loop, and the saved bandwidth went to waste.

The fix was to write the widening by hand. The NEON kernel loads 16 int8 weights, widens them to four `float32x4` vectors, and uses fused multiply-adds against the activations:

```cpp
int8x16_t q  = vld1q_s8(w + k);
int16x8_t lo = vmovl_s8(vget_low_s8(q));
int16x8_t hi = vmovl_high_s8(q);
acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(a + k + 0));
// ... acc1..acc3 for the remaining 12 lanes
```

The per-channel scale is applied once per output element after the dot product, so dequantization costs almost nothing.

The result, F32 versus INT8:

| | F32 | INT8 |
|---|---|---|
| model file | 1.98 GB | 0.90 GB |
| prefill | 303 ms/token | 27.9 ms/token |
| decode | 9.5 tok/s | 23.0 tok/s |
| perplexity (wikitext-2, 2048 tokens) | 10.34 | 10.30 |

Prefill gains far more (10.9x) than decode (2.4x). Prefill multiplies many tokens against the same weights, so its higher arithmetic intensity spreads the cost of each weight load over more work. Perplexity barely moved, which is the check that quantization did not quietly damage the model.

## What is still rough

The pre-tokenizer approximates Qwen's Unicode character classes with block-range tests. English and other ASCII text tokenize exactly; Chinese and Japanese text tokenize well but not bit-identically to the reference tokenizer. Next on the list are BF16 weight storage, an integer-only NEON path using `sdot` with quantized activations, tiled matmul for batched prefill attention, and a paged KV cache for longer contexts.

If you want to build one yourself, set up a reference you can diff against before doing any speed work. A logits comparison against HuggingFace turns "the output looks fine" into a number, and every optimization after it, from the column-split matmul to the INT8 kernel, can be checked against the same test.

The code is at [github.com/mitsa-ng/nanollm](https://github.com/mitsa-ng/nanollm).
