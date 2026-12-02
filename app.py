"""Local-only HTTP server. Nothing is uploaded or persisted by prediction endpoints."""
import argparse, json, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from config import MODULES
from model import ALGORITHMS, DATA, get_model, predict
from report import create_pdf
ROOT=Path(__file__).resolve().parent
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass # do not log clinical inputs
    def send_bytes(self,content,kind,status=200,download=None):
        self.send_response(status); self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
        if download:self.send_header('Content-Disposition',f'attachment; filename="{download}"')
        self.end_headers();self.wfile.write(content)
    def json(self,value,status=200):self.send_bytes(json.dumps(value,allow_nan=False).encode(),'application/json; charset=utf-8',status)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path in ['/','/app.js','/style.css']:
            file={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[path];mime={'/':'text/html','/app.js':'text/javascript','/style.css':'text/css'}[path];self.send_bytes((ROOT/'static'/file).read_bytes(),mime+'; charset=utf-8')
        elif path=='/api/modules':self.json({'modules':[{'key':k,'name':v['name'],'description':v['description'],'source':v['source'],'available':(DATA/f'{k}.csv').exists()} for k,v in MODULES.items()],'algorithms':ALGORITHMS})
        elif path=='/health':self.json({'status':'ok'})
        else:self.json({'error':'Not found'},404)
    def do_POST(self):
        path=urlsplit(self.path).path
        # Reject cross-site requests; JSON only; no cross-origin access.
        if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):return self.json({'error':'Cross-origin request rejected'},403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=32768 or self.headers.get_content_type()!='application/json': raise ValueError('Invalid request body.')
            body=json.loads(self.rfile.read(n)); key=body.get('module')
            if key not in MODULES: raise ValueError('Unknown module.')
            if path=='/api/train':self.json(get_model(key)['meta'])
            elif path in ['/api/predict','/api/report']:
                r=predict(key,body.get('algorithm'),body.get('values'))
                if path=='/api/report':self.send_bytes(create_pdf(r),'application/pdf',download='MedInsight_educational_report.pdf')
                else:self.json(r)
            else:self.json({'error':'Not found'},404)
        except (ValueError,TypeError,KeyError,AttributeError) as e:self.json({'error':str(e)},400)
        except Exception as e:
            print('Application error:',type(e).__name__,flush=True);self.json({'error':'Unexpected training or report error. Check dataset and installation.'},500)
def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8502);p.add_argument('--open',action='store_true');args=p.parse_args();url=f'http://127.0.0.1:{args.port}'
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler); print(f'MedInsight AI ready: {url}\nKeep this window open. Ctrl+C stops the app.',flush=True)
    if args.open: threading.Timer(.3,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
