import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from jsample.cli import main
from jsample.sampler import label_balance, load_records, sample_records, split_records


class SamplerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_lines(self, name: str, lines: list[str]) -> Path:
        path = self.root / name
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path

    def test_load_records_skips_invalid(self) -> None:
        path = self.write_lines('data.jsonl', [
            json.dumps({'id': 1, 'label': 'a'}),
            '{bad json',
            '[]',
            json.dumps({'id': 2, 'label': 'b'}),
        ])
        records = load_records(path, skip_invalid=True)
        self.assertEqual([record['id'] for record in records], [1, 2])

    def test_load_records_reports_line_number(self) -> None:
        path = self.write_lines('data.jsonl', [json.dumps({'id': 1}), '{bad json'])
        with self.assertRaisesRegex(ValueError, 'line 2'):
            load_records(path)

    def test_sample_records_is_deterministic(self) -> None:
        records = [{'id': index} for index in range(20)]
        first = sample_records(records, 5, 42)
        second = sample_records(records, 5, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertEqual(records[0], {'id': 0})

    def test_sample_records_returns_all_when_n_is_large(self) -> None:
        records = [{'id': 1}, {'id': 2}]
        self.assertEqual(sample_records(records, 3, 7), records)

    def test_sample_records_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            sample_records([], -1, 7)

    def test_label_balance_sorts_by_count(self) -> None:
        records = [{'label': 'b'}, {'label': 'a'}, {'label': 'b'}, {'x': 1}]
        self.assertEqual(label_balance(records), {'b': 2, 'a': 1, '<missing>': 1})

    def test_split_records_is_deterministic(self) -> None:
        records = [{'id': index, 'label': 'a' if index % 2 else 'b'} for index in range(10)]
        first = split_records(records, (0.8, 0.1, 0.1), 5)
        second = split_records(records, (0.8, 0.1, 0.1), 5)
        self.assertEqual(first, second)
        self.assertEqual(len(first['train']), 8)
        self.assertEqual(len(first['validation']), 1)
        self.assertEqual(len(first['test']), 1)
        combined = first['train'] + first['validation'] + first['test']
        self.assertEqual({record['id'] for record in combined}, set(range(10)))

    def test_split_records_rejects_zero_total(self) -> None:
        with self.assertRaises(ValueError):
            split_records([], (0.0, 0.0, 0.0), 5)

    def test_cli_writes_sample(self) -> None:
        path = self.write_lines('data.jsonl', [
            json.dumps({'id': 1, 'label': 'a'}),
            json.dumps({'id': 2, 'label': 'b'}),
            json.dumps({'id': 3, 'label': 'a'}),
        ])
        out = self.root / 'sample.jsonl'
        code = main([str(path), '--n', '2', '--seed', '42', '--out', str(out)])
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 2)

    def test_cli_split_writes_files(self) -> None:
        path = self.write_lines('data.jsonl', [
            json.dumps({'id': 1, 'label': 'a'}),
            json.dumps({'id': 2, 'label': 'b'}),
            json.dumps({'id': 3, 'label': 'a'}),
            json.dumps({'id': 4, 'label': 'b'}),
        ])
        out_dir = self.root / 'parts'
        code = main([str(path), '--split', '0.5,0.25,0.25', '--seed', '1', '--out-dir', str(out_dir)])
        self.assertEqual(code, 0)
        for name in ('train', 'validation', 'test'):
            self.assertTrue((out_dir / f'{name}.jsonl').exists())

    def test_cli_bad_json_returns_two(self) -> None:
        path = self.write_lines('data.jsonl', [json.dumps({'id': 1}), '{bad json'])
        code = main([str(path), '--n', '1'])
        self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()
