import csv
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import pandas_stats as ps

spec = importlib.util.spec_from_file_location('reference', Path(__file__).parent/'reference/pure_python_stats.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

class PandasChecks(unittest.TestCase):
    def test_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'fixture.csv'
            with p.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['page_id', 'ad_id', 'amount', 'label', 'empty', 'mixed'])
                w.writerows([['001','a',2,'b','',1],['001','a',4,'a','N/A','bad'],
                             ['001','b','','a','',3],['','c',0,'[]','',4]])
            headers, rows, kinds, _ = ps.load_dataset(p)
            frame = ps.prepare_frame(headers, rows, kinds)
            for indices in ([0,1,2,3],[0,1],[2],[3]):
                actual = ps.summarize(frame.iloc[indices], kinds)
                expected = reference.summarize(headers, rows, kinds, indices)
                self.assert_nested(expected, actual)
            ps.analyze(p, Path(tmp)/'pandas')
            reference.analyze(p, Path(tmp)/'pure')
            for filename in ['by_page_id.jsonl.gz','by_page_id_ad_id.jsonl.gz']:
                def read(folder):
                    with gzip.open(Path(tmp)/folder/filename,'rt') as f:
                        return {json.dumps(r['group'],sort_keys=True):r for r in map(json.loads,f)}
                self.assert_nested(read('pure'),read('pandas'))
            from compare_outputs import compare
            self.assertTrue(compare(Path(tmp)/'pure',Path(tmp)/'pandas')['passed'])
            with self.assertRaises(ValueError):
                ps.analyze(p,Path(tmp)/'pandas')

    def assert_nested(self,a,b):
        if isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a: self.assert_nested(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b): self.assert_nested(x,y)
        elif isinstance(a,(int,float)):
            self.assertAlmostEqual(a,b)
        else: self.assertEqual(a,b)

    def test_empty_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'empty.csv';p.write_text('page_id,ad_id,value\n')
            result=ps.analyze(p,Path(tmp)/'out')
            self.assertEqual(result['rows'],0)
            self.assertEqual(result['groups'][0]['group_count'],0)

if __name__ == '__main__': unittest.main()
