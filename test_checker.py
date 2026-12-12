import unittest, json, tempfile, csv
from pathlib import Path
from fastapi.testclient import TestClient
from checker import normalize,compare,scan
from cli import export
from app import app

DATA=json.loads((Path(__file__).resolve().parents[1]/'data/cases.json').read_text())
Q=DATA['query']
class CheckerTests(unittest.TestCase):
    def test_normalization(self): self.assertEqual(normalize('ＦＲＥＳＨ, Green FOOD!'),'fresh green food')
    def test_identical(self): self.assertEqual(compare(Q,Q)['score'],100)
    def test_partial(self): self.assertTrue(compare(Q,DATA['cases'][2]['text'])['flagged'])
    def test_unrelated(self): self.assertFalse(compare(Q,DATA['cases'][-1]['text'])['flagged'])
    def test_empty(self): self.assertRaises(ValueError,normalize,'')
    def test_size(self): self.assertRaises(ValueError,normalize,'word '*2000)
    def test_short(self): self.assertRaises(ValueError,normalize,'two words')
    def test_threshold(self): self.assertRaises(ValueError,compare,Q,Q,float('nan'))
    def test_source_count(self): self.assertRaises(ValueError,scan,Q,{})
    def test_source_name(self): self.assertRaises(ValueError,scan,Q,{'':Q})
    def test_corpus_independent(self):
        self.assertEqual(compare(Q,Q)['score'],scan(Q,{'a':Q,'b':DATA['cases'][-1]['text']})['results'][0]['score'])
    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            export(scan(Q,{'=1+1':Q}),tmp)
            with (Path(tmp)/'report.csv').open() as f: self.assertEqual(next(csv.DictReader(f))['source'],"'=1+1")
            self.assertEqual(json.loads((Path(tmp)/'report.json').read_text())['results'][0]['score'],100)
    def test_api_valid(self):
        res=TestClient(app).post('/api/check',json={'query':Q,'sources':{'copy':Q}})
        self.assertEqual(res.status_code,200); self.assertTrue(res.json()['results'][0]['flagged'])
    def test_api_invalid(self): self.assertEqual(TestClient(app).post('/api/check',json={'query':'','sources':{'copy':Q}}).status_code,400)
    def test_api_health(self): self.assertEqual(TestClient(app).get('/health').json(),{'status':'ok'})
    def test_api_examples(self): self.assertEqual(len(TestClient(app).get('/api/examples').json()['cases']),12)

if __name__=='__main__': unittest.main()
