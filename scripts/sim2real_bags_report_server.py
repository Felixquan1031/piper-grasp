#!/usr/bin/env python3
"""Read-only loopback report server; proxies the already running camera station."""
from pathlib import Path
import argparse,json,hashlib
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.request import urlopen
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--port',type=int,default=8768);a=p.parse_args();root=a.directory.resolve()
class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*args,**kw):super().__init__(*args,directory=str(root),**kw)
 def log_message(self,*_):pass
 def do_GET(self):
  if self.path.startswith('/live.jpg') or self.path=='/camera-status':
   try:
    path='/frame.jpg' if self.path.startswith('/live.jpg') else '/status'
    with urlopen('http://127.0.0.1:8766'+path,timeout=2) as r:body=r.read();typ=r.headers['Content-Type']
   except Exception as e:self.send_error(503,str(e));return
  elif self.path=='/bundle-status':
   raw=(root/'scene_parameters.json').read_bytes();sha=hashlib.sha256(raw).hexdigest();val=root/'isaac_rigid_validation.json';rigid=json.loads(val.read_text()) if val.exists() else {};image=root/'isaac_geometry_current.png';body=json.dumps({'parameters':json.loads(raw),'rigid':rigid,'rigid_current':rigid.get('parameters_sha256')==sha,'preview_mtime':image.stat().st_mtime if image.exists() else 0}).encode();typ='application/json'
  else:return super().do_GET()
  self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
