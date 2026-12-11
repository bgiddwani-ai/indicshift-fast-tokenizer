# IndicShift native hot paths

An optional C++17/pybind11 accelerator for IndicShift 1.x. It uses the verified
mapping tables and executes the original BPE vocabulary through tiktoken 0.14.0.
The original Hugging Face BPE engine remains available as a fallback. Vocabulary,
merges, leading-space rules, Unicode version and token IDs are unchanged.

Implemented paths:

- Dense frozen lookup tables for script/digit mapping and its inverse.
- Compiled UTF-8 traversal and transform state machines.
- Exact-rank tiktoken BPE for the two checksum-verified tokenizer files, avoiding
  offsets/Encoding object construction on scalar calls. Short batches avoid
  creating a Python thread pool.
- Native token-ID to byte lookup with a Python-compatible exceptional-input path.
- Fused valid-UTF-8 batch decoding, without per-document Python decode calls.
- Native incremental inverse transform for stateful streaming.
- Interpreter-lock release during native operations; bounded independent batch
  workers on sufficiently large inputs (at least eight texts / 64 KiB).
- `TOKENIZERS_PARALLELISM` and `RAYON_NUM_THREADS` control batch parallelism.

Build the extension with a C++17 compiler and Python development headers:

```sh
uv pip install ./native
```

Install the patched Python package as well. Both parts are required for native
acceleration. `indic_shift.load('262k').backend` reports `native` or `python`.
Set `INDIC_SHIFT_DISABLE_NATIVE=1` before loading a tokenizer to use the reference
Python path. If the extension is not installed, the package falls back to Python.
Set `INDIC_SHIFT_BPE_BACKEND=tokenizers` before the first load to keep the compiled
transforms and decoder while using the original BPE engine. `tok.bpe_backend`
reports `tiktoken` or `tokenizers`. Unknown tokenizer files or untested tiktoken
versions automatically retain the original BPE engine. Load caching means these
settings should be chosen in a fresh process.

Only valid UTF-8 whole-document batches use the fused decoder. Malformed UTF-8,
unusual token-index types, generators and strict-error batch decoding retain the
reference Python behavior. The streaming API preserves its original incremental
UTF-8 decoder and emits only finalized text. Continue to use `StreamDecoder` for
token chunks and `flush()` at text-run boundaries; independent slice decoding is
not a valid streaming implementation.

Dense native tables increase resident memory. The supplied measurements report
both speed and memory; no GPU execution or model weights are involved.

License: Apache-2.0. The original IndicShift source and frozen Unicode tables
retain their upstream Apache-2.0 / Unicode-3.0 notices.
