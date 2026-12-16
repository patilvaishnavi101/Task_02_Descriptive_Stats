#!/usr/bin/env python3
"""Task 2: full-column descriptive statistics overall and at two grouping levels.

Pandas implementation; independent statistical calculations.
CSV validation and type/missing policies preserve the Phase 2 contract.
Accepts one CSV or a ZIP containing exactly one CSV.
Grouped JSON Lines are gzip-compressed to keep the complete output manageable.
"""
import argparse
import csv
import gzip
import io
import json
import math
import re
import zipfile
from collections import Counter
import pandas as pd
import numpy as np
from contextlib import contextmanager
from datetime import date
from pathlib import Path

MISSING = {'', 'n/a', 'na', 'null', 'none', 'nan'}
NUMBER = re.compile(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][+-]?\d+)?')
NUMERIC_TYPES = {'integer', 'float'}


def clean(value):
    value = value.strip()
    return None if value.casefold() in MISSING else value


def parse_number(value):
    """Accept finite numbers and dollar-prefixed, properly grouped numbers."""
    if value is None:
        return None
    text = value.removeprefix('$').strip()
    if not NUMBER.fullmatch(text):
        return None
    if not any(x in text.lower() for x in ('.', 'e')):
        return int(text.replace(',', ''))
    number = float(text.replace(',', ''))
    return number if math.isfinite(number) else None


def infer_type(values, name=''):
    present = [v for v in values if v is not None]
    if not present:
        return 'empty'
    # Identifiers stay categorical even when their CSV representation is numeric.
    if name.casefold() == 'id' or name.casefold().endswith('_id'):
        return 'identifier'
    numbers = [parse_number(v) for v in present]
    if all(v is not None for v in numbers):
        return 'integer' if all(isinstance(v, int) or v.is_integer() for v in numbers) else 'float'
    try:
        for v in present:
            date.fromisoformat(v)
        return 'date'
    except ValueError:
        pass
    if all(v.startswith('{') and v.endswith('}') for v in present):
        return 'structured_text (dictionary-like)'
    if all(v.startswith('[') and v.endswith(']') for v in present):
        return 'structured_text (list-like)'
    return 'mixed_numeric_text' if any(v is not None for v in numbers) else 'text'


@contextmanager
def input_text(path, encoding):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            members = [i for i in archive.infolist() if not i.is_dir()
                       and i.filename.lower().endswith('.csv')
                       and not i.filename.startswith('__MACOSX/')]
            if len(members) != 1:
                raise ValueError('ZIP must contain exactly one CSV; otherwise supply an extracted CSV.')
            with archive.open(members[0]) as raw:
                with io.TextIOWrapper(raw, encoding=encoding, newline='') as text:
                    yield text, members[0].filename
    else:
        with path.open(encoding=encoding, newline='') as text:
            yield text, path.name


def load_dataset(path, encoding='utf-8-sig'):
    """Load CSV once; groups later store row indexes, not copies of the data."""
    rows = []
    with input_text(Path(path), encoding) as (handle, dataset_name):
        reader = csv.reader(handle, strict=True)
        headers = next(reader, None)
        if not headers or any(not h.strip() for h in headers) or len(set(headers)) != len(headers):
            raise ValueError('CSV requires nonempty, unique column names.')
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f'Record ending at line {reader.line_num}: expected {len(headers)} fields, got {len(row)}.')
            rows.append(tuple(clean(v) for v in row))
    kinds = {h: infer_type([row[i] for row in rows], h) for i, h in enumerate(headers)}
    return headers, rows, kinds, dataset_name


def prepare_frame(headers, rows, kinds):
    frame = pd.DataFrame(rows, columns=headers)
    for name in headers:
        if kinds[name] in NUMERIC_TYPES:
            frame[name] = pd.to_numeric(frame[name].map(parse_number), errors='raise')
    return frame


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Numeric range exceeds supported finite statistics.')
    return value


def categorical_stats(series):
    present = series.dropna()
    frequencies = present.value_counts()
    # Pandas does not promise alphabetical mode selection for tied counts.
    ordered = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:5]
    top = [[str(value), int(count)] for value, count in ordered]
    return dict(count=int(present.count()), unique=int(present.nunique()),
                mode=top[0][0] if top else None,
                mode_frequency=top[0][1] if top else 0, top_5=top)


def summarize(frame, kinds, numeric_summary=None):
    n = len(frame)
    numeric = [c for c in frame if kinds[c] in NUMERIC_TYPES]
    categorical = [c for c in frame if c not in numeric]
    # Explicit describe calls meet the assignment for both families. Custom
    # categorical output below resolves ties consistently with Phase 2.
    if numeric_summary is None and numeric:
        numeric_summary = frame[numeric].describe()
    if categorical and n > 1:
        frame[categorical].astype(object).describe()
    missing = frame.isna().sum()
    stats = {}
    for name in frame:
        item = dict(inferred_type=kinds[name], missing=int(missing[name]),
                    missing_percentage=int(missing[name])*100/n if n else 0.0)
        if kinds[name] in NUMERIC_TYPES:
            if n == 1:
                value = scalar(frame[name].iloc[0])
                item.update(count=int(value is not None), mean=value, minimum=value,
                            maximum=value, median=value, std_dev=None)
            else:
                metrics = dict(count='count', mean='mean', minimum='min',
                               maximum='max', median='50%', std_dev='std')
                item.update({out: scalar(numeric_summary.loc[metric, name])
                             for out, metric in metrics.items()})
                item['count'] = int(item['count'])
        else:
            if n == 1:
                value = scalar(frame[name].iloc[0])
                item.update(count=int(value is not None), unique=int(value is not None),
                            mode=value, mode_frequency=int(value is not None),
                            top_5=[[value, 1]] if value is not None else [])
            else:
                item.update(categorical_stats(frame[name]))
            if kinds[name] == 'mixed_numeric_text':
                item['numeric_parseable_count'] = int(frame[name].map(parse_number).notna().sum())
        stats[name] = item
    return dict(row_count=n, column_count=len(frame.columns), column_stats=stats)


def group_sort_key(key):
    # Distinguish null from any literal value and keep runs deterministic.
    return tuple((value is not None, value or '') for value in key)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def singleton_summary(values, columns, kinds):
    stats = {}
    for name, raw in zip(columns, values):
        value = scalar(raw)
        present = value is not None
        item = dict(inferred_type=kinds[name], missing=int(not present),
                    missing_percentage=0.0 if present else 100.0)
        if kinds[name] in NUMERIC_TYPES:
            item.update(count=int(present), mean=value, minimum=value,
                        maximum=value, median=value, std_dev=None)
        else:
            item.update(count=int(present), unique=int(present), mode=value,
                        mode_frequency=int(present), top_5=[[value, 1]] if present else [])
            if kinds[name] == 'mixed_numeric_text':
                item['numeric_parseable_count'] = int(parse_number(value) is not None)
        stats[name] = item
    return dict(row_count=1, column_count=len(columns), column_stats=stats)


def write_grouped(path, frame, kinds, keys):
    grouped = frame.groupby(keys, dropna=False, sort=True)
    numeric = [c for c in frame if kinds[c] in NUMERIC_TYPES]
    aggregates = grouped[numeric].agg(['count', 'mean', 'min', 'max', 'median', 'std']) if numeric else None
    indices = grouped.indices
    # Pandas sorts nulls last. Phase 2 sorts them first; align explicitly.
    def normalized(key):
        return tuple(scalar(v) for v in (key if isinstance(key, tuple) else (key,)))
    ordered = sorted(enumerate(indices.items()), key=lambda entry: group_sort_key(normalized(entry[1][0])))
    accounted_rows = singleton_count = group_count = 0
    # Row tuples avoid constructing hundreds of thousands of singleton frames.
    row_values = list(frame.itertuples(index=False, name=None))
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as handle:
        for ordinal, (key, positions) in ordered:
            if len(positions) == 1:
                result = singleton_summary(row_values[positions[0]], frame.columns, kinds)
            else:
                summary = None
                if aggregates is not None:
                    summary = aggregates.iloc[ordinal].unstack(level=0).rename(index={'median': '50%'})
                result = summarize(frame.iloc[positions], kinds, summary)
            result = dict(group=dict(zip(keys, normalized(key))), **result)
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
            accounted_rows += len(positions)
            singleton_count += len(positions) == 1
            group_count += 1
            if group_count % 50000 == 0:
                print(f'  Wrote {group_count:,} groups for {", ".join(keys)}', flush=True)
    if accounted_rows != len(frame):
        raise ValueError('Groups do not partition the dataset.')
    return dict(keys=keys, group_count=group_count, singleton_groups=singleton_count,
                accounted_rows=accounted_rows, file=path.name)


def analyze(path, output_dir, encoding='utf-8-sig'):
    path, output_dir = Path(path), Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError('Output directory must be new or empty. Choose another --output-dir.')
    print('Loading data and inferring column types...', flush=True)
    headers, rows, kinds, dataset_name = load_dataset(path, encoding)
    missing_keys = {'page_id', 'ad_id'} - set(headers)
    if missing_keys:
        raise ValueError('Task 2 requires grouping columns: '+', '.join(sorted(missing_keys)))
    output_dir.mkdir(parents=True, exist_ok=True)
    # A manifest is written last: its presence signifies successful completion.
    print(f'Loaded {len(rows):,} rows and {len(headers)} columns.', flush=True)
    frame = prepare_frame(headers, rows, kinds)
    del rows
    dataset = summarize(frame, kinds)
    dataset['dataset'] = dataset_name
    write_json(output_dir/'dataset_stats.json', dataset)
    print('Writing all page groups...', flush=True)
    page = write_grouped(output_dir/'by_page_id.jsonl.gz', frame, kinds, ['page_id'])
    print('Writing all page–ad groups...', flush=True)
    ad = write_grouped(output_dir/'by_page_id_ad_id.jsonl.gz', frame, kinds, ['page_id', 'ad_id'])
    summary = dict(dataset=dataset_name, rows=len(frame), columns=len(headers),
                   type_counts=dict(Counter(kinds.values())),
                   missing_counts={k:v['missing'] for k,v in dataset['column_stats'].items()},
                   groups=[page, ad], sample_standard_deviation_ddof=1)
    write_json(output_dir/'run_summary.json', summary)
    print(json.dumps(summary, indent=2))
    print(f'Complete. Results: {output_dir.resolve()}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path, help='CSV or ZIP containing one CSV')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/pandas'))
    parser.add_argument('--encoding', default='utf-8-sig', help='Explicit encoding; decoding errors are not ignored')
    args = parser.parse_args()
    try:
        analyze(args.csv_path, args.output_dir, args.encoding)
    except (OSError, UnicodeError, ValueError, OverflowError, csv.Error, zipfile.BadZipFile) as error:
        parser.exit(1, f'Error: {error}\nPartial outputs, if any, have no completed run_summary.json.\n')


if __name__ == '__main__':
    main()
