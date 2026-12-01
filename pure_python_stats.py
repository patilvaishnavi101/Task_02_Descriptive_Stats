#!/usr/bin/env python3
"""Task 2: full-column descriptive statistics overall and at two grouping levels.

Standard library only. Accepts one CSV or a ZIP containing exactly one CSV.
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
from collections import Counter, defaultdict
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


def compute_numeric_stats(values):
    """Compute the six requested statistics; sample SD is null for n < 2."""
    n = len(values)
    if not n:
        return dict(count=0, mean=None, minimum=None, maximum=None, std_dev=None, median=None)
    mean = math.fsum(values) / n
    ordered = sorted(values)
    mid = n // 2
    median = ordered[mid] if n % 2 else (ordered[mid-1] + ordered[mid]) / 2
    sd = math.sqrt(math.fsum((v-mean)**2 for v in values) / (n-1)) if n > 1 else None
    result = dict(count=n, mean=mean, minimum=ordered[0], maximum=ordered[-1], std_dev=sd, median=median)
    if any(isinstance(v, float) and not math.isfinite(v) for v in result.values()):
        raise ValueError('Numeric range exceeds supported finite floating-point statistics.')
    return result


def compute_categorical_stats(values):
    frequencies = Counter(values)
    # nsmallest avoids fully sorting high-cardinality fields; deterministic ties.
    from heapq import nsmallest
    top = nsmallest(5, frequencies.items(), key=lambda item: (-item[1], item[0]))
    return dict(count=len(values), unique=len(frequencies),
                mode=top[0][0] if top else None,
                mode_frequency=top[0][1] if top else 0, top_5=top)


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


def summarize(headers, rows, kinds, indexes):
    """Use a fixed dataset-level schema so types do not drift between groups."""
    n = len(indexes)
    stats = {}
    for i, name in enumerate(headers):
        values = [rows[j][i] for j in indexes if rows[j][i] is not None]
        item = dict(inferred_type=kinds[name], missing=n-len(values),
                    missing_percentage=(n-len(values))*100/n if n else 0.0)
        if kinds[name] in NUMERIC_TYPES:
            item.update(compute_numeric_stats([parse_number(v) for v in values]))
        else:
            item.update(compute_categorical_stats(values))
            if kinds[name] == 'mixed_numeric_text':
                item['numeric_parseable_count'] = sum(parse_number(v) is not None for v in values)
        stats[name] = item
    return dict(row_count=n, column_count=len(headers), column_stats=stats)


def build_groups(headers, rows, keys):
    positions = [headers.index(k) for k in keys]
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[tuple(row[p] for p in positions)].append(index)
    return groups


def group_sort_key(key):
    # Distinguish null from any literal value and keep runs deterministic.
    return tuple((value is not None, value or '') for value in key)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_grouped(path, headers, rows, kinds, keys):
    groups = build_groups(headers, rows, keys)
    accounted_rows = 0
    singleton_count = 0
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as handle:
        for number, key in enumerate(sorted(groups, key=group_sort_key), 1):
            indexes = groups[key]
            result = dict(group=dict(zip(keys, key)), **summarize(headers, rows, kinds, indexes))
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
            accounted_rows += len(indexes)
            singleton_count += len(indexes) == 1
            if number % 50000 == 0:
                print(f'  Wrote {number:,} groups for {", ".join(keys)}', flush=True)
    if accounted_rows != len(rows):
        raise ValueError('Internal grouping error: groups do not partition the dataset.')
    return dict(keys=keys, group_count=len(groups), singleton_groups=singleton_count,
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
    dataset = summarize(headers, rows, kinds, range(len(rows)))
    dataset['dataset'] = dataset_name
    write_json(output_dir/'dataset_stats.json', dataset)
    print('Writing all page groups...', flush=True)
    page = write_grouped(output_dir/'by_page_id.jsonl.gz', headers, rows, kinds, ['page_id'])
    print('Writing all page–ad groups...', flush=True)
    ad = write_grouped(output_dir/'by_page_id_ad_id.jsonl.gz', headers, rows, kinds, ['page_id', 'ad_id'])
    summary = dict(dataset=dataset_name, rows=len(rows), columns=len(headers),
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
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/pure_python'))
    parser.add_argument('--encoding', default='utf-8-sig', help='Explicit encoding; decoding errors are not ignored')
    args = parser.parse_args()
    try:
        analyze(args.csv_path, args.output_dir, args.encoding)
    except (OSError, UnicodeError, ValueError, OverflowError, csv.Error, zipfile.BadZipFile) as error:
        parser.exit(1, f'Error: {error}\nPartial outputs, if any, have no completed run_summary.json.\n')


if __name__ == '__main__':
    main()
