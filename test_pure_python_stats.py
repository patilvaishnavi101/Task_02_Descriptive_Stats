"""Small, independent checks of numeric formulas and grouping semantics."""
import csv
import gzip
import json
import statistics
import tempfile
import unittest
import zipfile
from pathlib import Path
from pure_python_stats import (analyze, build_groups, compute_numeric_stats,
                               infer_type, load_dataset, parse_number, summarize)


class StatsTests(unittest.TestCase):
    def test_numeric_reference(self):
        for values in ([1, 2, 3, 4], [-5, 0, 11], [0, 0, 0], [9]):
            got = compute_numeric_stats(values)
            self.assertEqual(got['median'], statistics.median(values))
            self.assertAlmostEqual(got['mean'], statistics.mean(values))
            self.assertEqual(got['minimum'], min(values))
            self.assertEqual(got['maximum'], max(values))
            if len(values) > 1:
                self.assertAlmostEqual(got['std_dev'], statistics.stdev(values))
            else:
                self.assertIsNone(got['std_dev'])
        self.assertIsNone(compute_numeric_stats([])['mean'])

    def test_types_and_parsing(self):
        self.assertEqual(parse_number('$1,234.56'), 1234.56)
        self.assertIsNone(parse_number('12,34'))
        self.assertIsNone(parse_number('1e9999'))
        self.assertEqual(infer_type(['001', '002'], 'page_id'), 'identifier')
        self.assertEqual(infer_type(['1', 'bad']), 'mixed_numeric_text')
        self.assertEqual(infer_type([None, None]), 'empty')

    def test_grouped_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.csv'
            with path.open('w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(['page_id', 'ad_id', 'amount', 'label', 'empty', 'mixed'])
                w.writerows([['001', 'a', 2, 'b', '', 1],
                             ['001', 'a', 4, 'a', 'N/A', 'bad'],
                             ['001', 'b', '', 'a', '', 3],
                             ['', 'c', 0, '[]', '', 4]])
            headers, rows, kinds, _ = load_dataset(path)
            groups = build_groups(headers, rows, ['page_id', 'ad_id'])
            self.assertEqual(len(groups), 3)
            result = summarize(headers, rows, kinds, groups[('001', 'a')])
            self.assertEqual(result['column_stats']['amount']['mean'], 3)
            self.assertAlmostEqual(result['column_stats']['amount']['std_dev'], 2**0.5)
            self.assertEqual(result['column_stats']['label']['mode'], 'a')
            missing = summarize(headers, rows, kinds, [2])['column_stats']['amount']
            self.assertEqual(missing['inferred_type'], 'integer')
            self.assertEqual(missing['count'], 0)
            self.assertIsNone(missing['mean'])
            self.assertEqual(missing['missing_percentage'], 100)
            self.assertEqual(len(build_groups(headers, rows, ['page_id'])), 2)
            archive = Path(tmp)/'fixture.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.write(path, path.name)
            self.assertEqual(load_dataset(archive)[:3], (headers, rows, kinds))
            out = Path(tmp)/'out'
            summary = analyze(archive, out)
            self.assertEqual(summary['groups'][1]['group_count'], 3)
            with gzip.open(out/'by_page_id_ad_id.jsonl.gz', 'rt', encoding='utf-8') as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(sum(r['row_count'] for r in records), 4)
            self.assertEqual(records[0]['group']['page_id'], None)
            with self.assertRaises(ValueError):
                analyze(path, out)

    def test_header_only_and_bad_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.csv'
            path.write_text('page_id,ad_id,value\n', encoding='utf-8')
            h, rows, kinds, _ = load_dataset(path)
            self.assertEqual(summarize(h, rows, kinds, [])['row_count'], 0)
            path.write_text('page_id,ad_id\np,a,extra\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_dataset(path)


if __name__ == '__main__':
    unittest.main()
