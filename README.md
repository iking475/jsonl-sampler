# jsonl-sampler

`jsample` samples and splits JSONL datasets with a fixed seed and reports label balance.

## Why this exists

Small evaluation sets should be reproducible. The same file, seed, and sample size produce the same records, which makes spot checks and handoffs less ambiguous.

## Behavior

- Reads one JSON object per line and ignores blank lines.
- Reports the line number when a record is malformed.
- `--skip-invalid` drops malformed lines and non-object values.
- Sampling is without replacement through `random.Random(seed)`.
- Asking for more records than the file contains returns every record.
- Label counts go to stderr; sampled JSONL goes to stdout or `--out`.
- Splits use three weights and a deterministic shuffle.
- Leftover records from rounding go to train, then validation, then test.

## Usage

```sh
jsample data.jsonl --n 500 --seed 42
jsample data.jsonl --n 500 --seed 42 --out sample.jsonl
jsample data.jsonl --split 0.8,0.1,0.1 --seed 42 --out-dir parts
```

The first command prints sampled records to stdout and a summary to stderr:

```
sampled=500 labels=billing:212, support:188, <missing>:100
```

## Caveats

- The full input is loaded into memory; this is aimed at local dataset slices.
- Split sizes are approximate because integer counts cannot match every ratio.
- Missing label fields are counted as `<missing>`.
- `--out` and split files overwrite existing paths.
- Output keys are sorted so diffs stay stable.

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests
```
