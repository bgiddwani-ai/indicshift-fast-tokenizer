import importlib.util
import json
from pathlib import Path
import tempfile
import pytest

spec = importlib.util.spec_from_file_location('throughput', Path(__file__).resolve().parents[1] / 'benchmarks/throughput.py')
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)

def test_profile_lengths_batches_and_language_inclusion():
    rows = b.load_rows(None)
    assert {x['code'] for x in rows} == b.SUPPORTED
    cases = list(b.workloads(rows, 'matrix', 128, 4096))
    assert len(cases) == 20
    for case in cases:
        assert len(case['texts']) == case['batch_size']
        assert all(len(s) == case['length_chars'] for s in case['texts'])
    assert len(list(b.workloads(rows, 'sentence', 32, 4096))) == 23

def test_compare_rejects_changed_ids_even_when_token_counts_match():
    a = dict(label='Hindi', input_sha256='text', ids_sha256='ids-a', tokens=10, documents=1, input_bytes=100, encode_mib_s=1, decode_mib_s=2)
    good = {**a, 'encode_mib_s': 5, 'decode_mib_s': 12}
    assert b.compare([dict(mode='python', size='262k', cases=[a]), dict(mode='native', size='262k', cases=[good])])[0]['encode_speedup'] == 5
    with pytest.raises(AssertionError, match='ids_sha256'):
        b.compare([dict(mode='python', size='262k', cases=[a]), dict(mode='native', size='262k', cases=[{**good, 'ids_sha256': 'ids-b'}])])

def test_input_selection_preserves_text_and_rejects_unknown_languages():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'input.jsonl'
        text = '  नमस्ते\n\t'
        p.write_text(json.dumps(dict(code='hin_Deva', text=text, split='dev')) + '\n' + json.dumps(dict(code='hin_Deva', text='heldout', split='devtest')) + '\n')
        assert [x['text'] for x in b.load_rows(p)] == [text]
        p.write_text(json.dumps(dict(code='fra_Latn', text='bonjour')) + '\n')
        with pytest.raises(ValueError, match='unsupported language'):
            b.load_rows(p)

def test_long_text_source_interleaves_language_groups():
    rows = [dict(code='hin_Deva', text='H' * 20) for _ in range(20)] + [dict(code='ben_Beng', text='B' * 20) for _ in range(20)]
    case = next(b.workloads(rows, 'throughput', 1, 64))
    assert 'H' in case['texts'][0] and 'B' in case['texts'][0]
