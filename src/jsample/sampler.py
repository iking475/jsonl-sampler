import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

Record = dict[str, Any]


def load_records(path: str | Path, *, skip_invalid: bool = False) -> list[Record]:
    '''Read JSONL objects from path, optionally skipping bad lines.'''
    records: list[Record] = []
    with Path(path).open('r', encoding='utf-8') as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                if skip_invalid:
                    continue
                raise ValueError(f'invalid JSON on line {line_no}') from exc
            if not isinstance(item, dict):
                if skip_invalid:
                    continue
                raise ValueError(f'line {line_no} is not a JSON object')
            records.append(item)
    return records


def sample_records(records: Sequence[Record], n: int, seed: int) -> list[Record]:
    '''Return a deterministic sample without replacement.'''
    if n < 0:
        raise ValueError('sample size must be non-negative')
    if n >= len(records):
        return list(records)
    rng = random.Random(seed)
    return rng.sample(list(records), n)


def split_records(
    records: Sequence[Record],
    weights: Sequence[float],
    seed: int,
) -> dict[str, list[Record]]:
    '''Split records into train, validation, and test partitions.'''
    if len(weights) != 3:
        raise ValueError('split expects three weights')
    if any(weight < 0 for weight in weights):
        raise ValueError('split weights must be non-negative')
    total = sum(weights)
    if total <= 0:
        raise ValueError('split weights must sum to a positive value')

    names = ('train', 'validation', 'test')
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    counts = [int(len(shuffled) * (weight / total)) for weight in weights]
    for index in range(len(shuffled) - sum(counts)):
        counts[index % len(names)] += 1

    parts: dict[str, list[Record]] = {}
    cursor = 0
    for name, count in zip(names, counts):
        parts[name] = shuffled[cursor:cursor + count]
        cursor += count
    return parts


def label_balance(records: Iterable[Record], label_key: str = 'label') -> dict[str, int]:
    '''Count label values, with missing or non-scalar values grouped clearly.'''
    balance: dict[str, int] = {}
    for record in records:
        label = record.get(label_key, '<missing>')
        if label is None or not isinstance(label, (str, int, float, bool)):
            label = '<non-scalar>'
        key = str(label)
        balance[key] = balance.get(key, 0) + 1
    return dict(sorted(balance.items(), key=lambda item: (-item[1], item[0])))


def write_jsonl(path: str | Path, records: Iterable[Record]) -> None:
    '''Write records as sorted JSON lines.'''
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
