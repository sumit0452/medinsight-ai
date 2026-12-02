import unittest, json, threading, urllib.request, urllib.error, tempfile, io
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from config import MODULES
from model import clean_frame, train, predict, load_raw, validate, ALGORITHMS
from report import create_pdf
from app import Handler, ThreadingHTTPServer

# Generated fixtures test program behavior only; never used by the application.
def fixture(key):
    rng=np.random.default_rng(42); n=100; y=np.array([0,1]*50); d={}
    for f in MODULES[key]['features']:
        if f['type']=='number': d[f['key']]=rng.uniform(1,9,n)+y*2
        else:d[f['key']]=rng.choice(list(f['options']),n)
    mapping={'heart':(0,2),'diabetes':('Negative','Positive'),'kidney':('notckd','ckd'),'liver':(2,1),'breast':(0,1)}
    d[MODULES[key]['target']]=[mapping[key][v] for v in y];return pd.DataFrame(d)
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.bundles={k:train(k,load_raw(k) if k=='breast' else fixture(k)) for k in MODULES}
    def test_all_five_module_training(self):
        for k,b in self.bundles.items():
            with self.subTest(k=k):
                m=b['meta'];self.assertEqual(m['train']+m['test'],m['usable']);self.assertEqual(set(m['metrics']),set(ALGORITHMS));self.assertEqual(len(m['features']),8)
                for a,v in m['metrics'].items():self.assertEqual(sum(map(sum,v['matrix'])),m['test']);self.assertTrue(0<=v['auc']<=1)
    def test_all_five_module_predictions_and_shapley(self):
        for k,b in self.bundles.items():
            for a in ALGORITHMS:
                with self.subTest(k=k,a=a):
                    r=predict(k,a,b['meta']['samples'][0]['values'],b);self.assertIn(r['class'],(0,1));self.assertTrue(0<=r['score']<=1);self.assertAlmostEqual(r['reference_score']+sum(e['value'] for e in r['explanation']),r['score'],places=10)
    def test_duplicate_and_conflicting_labels(self):
        r=fixture('heart');dup=r.iloc[[0]].copy();bad=r.iloc[[1]].copy();bad['num']=0; x,y,n=clean_frame('heart',pd.concat([r,dup,bad]));self.assertEqual(len(x),99);self.assertFalse(x.duplicated().any())
    def test_missing_values(self):
        r=fixture('kidney');r.loc[:9,'sc']=np.nan;b=train('kidney',r);self.assertEqual(b['meta']['usable'],100)
    def test_invalid_values(self):
        b=self.bundles['breast']; v=b['meta']['samples'][0]['values'].copy();v['mean radius']='NaN'
        with self.assertRaises(ValueError):validate('breast',v)
        with self.assertRaises(ValueError):validate('breast',{})
    def test_pdf_all_modules(self):
        for k,b in self.bundles.items():
            r=predict(k,'rf',b['meta']['samples'][0]['values'],b);pdf=create_pdf(r);self.assertTrue(pdf.startswith(b'%PDF'));self.assertGreater(len(pdf),1000)
    def test_download_cache_schema(self):
        for k in ['heart','diabetes','kidney','liver']:
            with tempfile.TemporaryDirectory() as temp,patch('model.urllib.request.urlopen',return_value=io.BytesIO(fixture(k).to_csv(index=False).encode())) as mock:
                load_raw(k,temp);load_raw(k,temp);self.assertEqual(mock.call_count,1);self.assertTrue((Path(temp)/f'{k}.csv').exists())
    def test_network_failure_no_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as temp,patch('model.urllib.request.urlopen',side_effect=OSError('offline')):
            with self.assertRaises(ValueError):load_raw('heart',temp)
            self.assertFalse((Path(temp)/'heart.csv').exists())
    def test_invalid_download_not_cached(self):
        with tempfile.TemporaryDirectory() as temp,patch('model.urllib.request.urlopen',return_value=io.BytesIO(b'a,b\n1,2')):
            with self.assertRaises(ValueError):load_raw('heart',temp)
            self.assertFalse((Path(temp)/'heart.csv').exists())
    def test_real_breast_cancer_data(self):
        b=self.bundles['breast'];self.assertEqual(b['meta']['rows'],569);self.assertEqual(b['meta']['usable'],569)
    def test_http_endpoints(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler);t=threading.Thread(target=server.serve_forever,daemon=True);t.start();base='http://127.0.0.1:'+str(server.server_port)
        def call(path,body=None):
            req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'});return urllib.request.urlopen(req,timeout=30).read()
        try:
            self.assertIn(b'MedInsight AI',call('/'));self.assertEqual(len(json.loads(call('/api/modules'))['modules']),5)
            with patch('app.get_model',return_value=self.bundles['breast']),patch('model.get_model',return_value=self.bundles['breast']):
                m=json.loads(call('/api/train',{'module':'breast'}));body={'module':'breast','algorithm':'rf','values':m['samples'][0]['values']};self.assertIn('score',json.loads(call('/api/predict',body)));self.assertTrue(call('/api/report',body).startswith(b'%PDF'))
                with self.assertRaises(urllib.error.HTTPError) as ex:call('/api/predict',{'module':'breast','algorithm':'rf','values':{}})
                self.assertEqual(ex.exception.code,400)
        finally:server.shutdown();server.server_close();t.join()
if __name__=='__main__':unittest.main()
