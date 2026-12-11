# IndicShift fast tokenizer

An independently installable IndicShift source tree with compiled C++17 transforms,
decoding and streaming, plus exact-vocabulary tiktoken BPE. This is the performance
subrepository of `indicshift-tokenizer-evaluation`. The vocabulary, merge rules and
IDs are retained. The original upstream README is [README_UPSTREAM.md](README_UPSTREAM.md).

## Install

Python 3.12 is the measured configuration. Source builds need a C++17 compiler and
Python development headers. A GPU is unnecessary.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install . ./native
python -c "import indic_shift; t=indic_shift.load('262k'); print(t.backend, t.bpe_backend)"
```

Expected: `native tiktoken`. The main repository also includes prebuilt CPython 3.12
Linux x86_64 wheels under `wheels/`. They were measured on Ubuntu 22.04/glibc 2.35.
Other platforms require a source build and independent validation.

## Run a throughput benchmark

The default throughput workload uses 4,096-character texts, batches of 128 and four
native workers. It is intended to exercise larger batches efficiently. Every trial,
CPU configuration and workload hash is saved; no trial is discarded to select a peak.

```bash
# Portable smoke benchmark: synthetic multilingual fixture, explicitly labeled.
python benchmarks/throughput.py --compare-python --output runs/smoke.json

# Real corpus downloaded with the parent repository's prepare_inputs.py.
python benchmarks/throughput.py --input /path/to/corpus.jsonl \
  --profile throughput --threads 4 --batch-size 128 --length 4096 \
  --compare-python --output runs/throughput.json

# Sentence-shaped, single-worker comparison; emits one row per language.
python benchmarks/throughput.py --input /path/to/corpus.jsonl \
  --profile sentence --threads 1 --batch-size 32 --compare-python \
  --output runs/sentence.json

# Complete length/batch sweep, retaining every cell.
python benchmarks/throughput.py --input /path/to/corpus.jsonl \
  --profile matrix --threads 4 --compare-python --output runs/matrix.json
```

On Linux add `--cpus 2,3,4,5` for a four-core allocation, or `--cpus 2 --threads 1`
for a one-core comparison. Choose CPUs actually available to the process.
Use the parent prepare script's `--fast-source` path rather than assuming sibling
paths when this repository is checked out as `fast-tokenizer/`.

Input is JSONL or gzipped JSONL: `{"code":"hin_Deva","text":"नमस्ते","split":"dev"}`.
Supported language/script codes are in `benchmarks/languages.json`. Input text is
used unchanged. The synthetic smoke fixture is not FLORES+ and has no fertility or
model-accuracy interpretation. The throughput profile constructs long mixed-language
texts and is not comparable to a 23-language sentence macro average.

`--compare-python` runs each backend in a fresh process, validates exact round trips,
and requires identical token-ID hashes. Without `--reference-source`, the baseline is
the patched package's Python/HF fallback. To compare the original pinned checkout, add
`--reference-source /path/to/upstream/src`. Default size is 262K; use `--size 131k` for 131K.

## Correctness tests

```bash
# Obtain the exact original reference used for differential tests.
git clone https://github.com/Chariot-AI/indic-shift.git reference
git -C reference checkout 01683e9dbb8a4c68f0b52edeeb494fee99bab6d1
python -m pip install '.[test,transformers]' hypothesis
export INDIC_SHIFT_REFERENCE="$PWD/reference"
python -m pytest tests tests_benchmark
INDIC_SHIFT_BPE_BACKEND=tokenizers python -m pytest tests
INDIC_SHIFT_DISABLE_NATIVE=1 python -m pytest tests
```

Upstream plus native differential acceptance: 174 tests passed in each of the three
modes on the measured Linux system. Coverage includes every Unicode scalar in
letter/digit contexts, random texts/IDs, strict errors and incremental streaming.
Benchmark-harness tests are additional to those 174.

## Results already measured

Across 23 FLORES+ languages, one CPU and sentence batches of 32:

| 262K | Original | Optimized |
|---|---:|---:|
| Encode MiB/s | 4.05 | 22.82 |
| Decode MiB/s | 13.97 | 123.53 |

These are language macro averages, not predictions for your machine. Full reports,
raw trials, regional results and all comparator revisions are in the parent repository.
262K added ready RSS rises from 215.2 to 280.3 MiB, and loading is slower. The native
implementation preserves IDs on all tested inputs; downstream model accuracy was
not separately benchmarked.

## Controls and provenance

Set `INDIC_SHIFT_DISABLE_NATIVE=1` for the Python/HF path, or
`INDIC_SHIFT_BPE_BACKEND=tokenizers` for native transforms/decode with HF BPE.
Choose these in a fresh process before the first load. Unknown asset hashes or
untested tiktoken versions retain HF BPE. tiktoken is pinned to 0.14.0.
Use `StreamDecoder` and `flush()` at text-run boundaries.

Base: Chariot-AI/indic-shift at `01683e9dbb8a4c68f0b52edeeb494fee99bab6d1`.
Modified package: `1.0.0+native.1`; extension: `0.1.0`.
See [native/README.md](native/README.md) and [SPEC.md](SPEC.md).
Original Apache-2.0 and Unicode-3.0 notices are retained.

The original upstream CI/release definitions are archived under
`.github/upstream-workflows/`; the active workflow builds and validates this native
derivative. Distribution checks include the native source and benchmark runner.
