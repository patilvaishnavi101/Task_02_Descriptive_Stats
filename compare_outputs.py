"""Stream Phase 2/3 outputs; exact structure, tolerant floating point checks."""
import argparse
import gzip
import itertools
import json
import math
from pathlib import Path


def compare(reference, candidate, rtol=1e-9, atol=1e-12):
    report = dict(checks=0, failures=0, maximum_absolute_numeric_difference=0.0, examples=[])

    def check(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                fail(path, 'different keys')
                return
            for key in a:
                check(a[key], b[key], path+'.'+key)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                fail(path, 'different lengths')
                return
            for i, (x, y) in enumerate(zip(a, b)):
                check(x, y, f'{path}[{i}]')
        else:
            report['checks'] += 1
            if isinstance(a, (float, int)) and isinstance(b, (float, int)):
                delta = abs(a-b)
                report['maximum_absolute_numeric_difference'] = max(report['maximum_absolute_numeric_difference'], delta)
                # Counts and integer extrema must agree exactly.
                equal = a == b if isinstance(a, int) and isinstance(b, int) else math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
            else:
                equal = type(a) is type(b) and a == b
            if not equal:
                fail(path, f'{a!r} != {b!r}')

    def fail(path, reason):
        report['failures'] += 1
        if len(report['examples']) < 20:
            report['examples'].append(dict(path=path, reason=reason))

    for name in ('dataset_stats.json', 'run_summary.json'):
        check(json.loads((reference/name).read_text()), json.loads((candidate/name).read_text()), name)
    report['groups_compared'] = {}
    for name in ('by_page_id.jsonl.gz', 'by_page_id_ad_id.jsonl.gz'):
        count = 0
        with gzip.open(reference/name, 'rt', encoding='utf-8') as a, gzip.open(candidate/name, 'rt', encoding='utf-8') as b:
            for i, (x, y) in enumerate(itertools.zip_longest(a, b), 1):
                if x is None or y is None:
                    fail(name, 'different number of groups')
                    break
                check(json.loads(x), json.loads(y), f'{name}:{i}')
                count += 1
                if count % 50000 == 0:
                    print(f'Compared {count:,} groups in {name}', flush=True)
        report['groups_compared'][name] = count
    report.update(relative_tolerance=rtol, absolute_tolerance=atol, passed=report['failures'] == 0)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--output', type=Path, default=Path('comparison_results.json'))
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; choose a new --output path.')
    result = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
