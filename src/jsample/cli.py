import argparse
import json
import sys
from pathlib import Path

from .sampler import label_balance, load_records, sample_records, split_records, write_jsonl


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('must be zero or greater')
    return parsed


def parse_weights(value: str) -> tuple[float, float, float]:
    parts = value.split(',')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('split must be three comma-separated numbers')
    try:
        weights = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('split values must be numbers') from exc
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise argparse.ArgumentTypeError('split values must be non-negative and not all zero')
    return weights[0], weights[1], weights[2]


def format_balance(balance: dict[str, int]) -> str:
    if not balance:
        return 'none'
    return ', '.join(f'{label}:{count}' for label, count in balance.items())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='jsample',
        description='Sample or split JSONL records with a fixed seed.',
    )
    parser.add_argument('input', type=Path, help='JSONL file to read')
    parser.add_argument('--n', type=non_negative_int, default=None, help='number of records to sample')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    parser.add_argument('--label-key', default='label', help='field used for balance reporting')
    parser.add_argument('--out', type=Path, help='write sampled records to this path')
    parser.add_argument('--split', type=parse_weights, help='three weights, for example 0.8,0.1,0.1')
    parser.add_argument('--out-dir', type=Path, default=Path('splits'), help='directory for split files')
    parser.add_argument('--skip-invalid', action='store_true', help='skip malformed lines instead of failing')
    return parser


def write_stdout(records: list[dict[str, object]]) -> None:
    for record in records:
        sys.stdout.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        records = load_records(args.input, skip_invalid=args.skip_invalid)
        if args.split is not None:
            parts = split_records(records, args.split, args.seed)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            for name, part in parts.items():
                write_jsonl(args.out_dir / f'{name}.jsonl', part)
                balance = label_balance(part, args.label_key)
                print(f'{name}: count={len(part)} labels={format_balance(balance)}', file=sys.stderr)
            return 0
        if args.n is None:
            parser.error('--n is required unless --split is used')
        sample = sample_records(records, args.n, args.seed)
        if args.out:
            write_jsonl(args.out, sample)
        else:
            write_stdout(sample)
        balance = label_balance(sample, args.label_key)
        print(f'sampled={len(sample)} labels={format_balance(balance)}', file=sys.stderr)
        return 0
    except (OSError, ValueError) as exc:
        print(f'jsample: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
