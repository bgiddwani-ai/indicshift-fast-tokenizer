# IndicShift native backend

Optional C++17 transform, decoding and streaming backend for IndicShift. The original
BPE vocabulary runs through tiktoken 0.14.0; token IDs and data files are unchanged.

Integration: [Chariot-AI/indic-shift#2](https://github.com/Chariot-AI/indic-shift/pull/2).
Until it is merged, install its source and this extension:

```sh
python -m pip install "git+https://github.com/bgiddwani-ai/indic-shift.git@perf/optional-native-tokenizer" .
python -c "import indic_shift; t = indic_shift.load('262k'); print(t.backend, t.bpe_backend)"
```

Requires Python 3.10+, a C++17 compiler and Python development headers.
Expected engines: `native tiktoken`. Set `INDIC_SHIFT_DISABLE_NATIVE=1` for the Python
fallback, or `INDIC_SHIFT_BPE_BACKEND=tokenizers` for the original BPE engine, before
loading in a fresh process. Native tables increase memory and load time.

The complete benchmark snapshot remains pinned in
[indicshift-tokenizer-evaluation](https://github.com/bgiddwani-ai/indicshift-tokenizer-evaluation).
