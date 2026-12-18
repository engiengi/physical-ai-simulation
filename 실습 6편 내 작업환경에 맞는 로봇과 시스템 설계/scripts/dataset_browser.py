"""Browse this course's recorded observations/actions; never starts a simulator."""
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from inspect_learning_data import inspect,ROOT

HTML='''<!doctype html><meta charset="utf-8"><title>시연 데이터 확인</title>
<style>body{font:17px sans-serif;margin:30px;max-width:1200px}img{max-width:42%;max-height:360px;margin:8px}pre{white-space:pre-wrap;background:#eee;padding:16px}input{width:65%}</style>
<h1>시연 데이터 확인</h1><p>저장된 관측과 행동입니다. 현재 시뮬레이터 화면이 아닙니다.</p>
<label>행 <input id="row" type="range" min="0" value="0"></label><span id="number"></span>
<button id="prev">이전</button><button id="next">다음</button>
<label>에피소드 <select id="episode"></select></label><p id="info"></p><div id="images"></div>
<h2>이 시점의 상태·행동·분할</h2><pre id="details"></pre>
<script>
const row=document.querySelector('#row');let total=0,requestId=0;
async function show(){const id=++requestId,n=+row.value;const v=await(await fetch('/row?i='+n)).json();if(id!==requestId)return;
 document.querySelector('#number').textContent=n+' / '+(total-1);
 document.querySelector('#details').textContent=JSON.stringify(v.row,null,2);
 document.querySelector('#images').replaceChildren(...v.images.map((_,j)=>{const im=new Image();im.src='/image?i='+n+'&j='+j;im.alt=v.images[j];return im}));}
fetch('/meta').then(r=>r.json()).then(v=>{total=v.rows;row.max=total-1;
 document.querySelector('#info').textContent=v.model+' | '+total+' rows | '+v.path;
 const select=document.querySelector('#episode');for(const e of v.episodes){const o=new Option(e.episode,e.index);select.add(o)}select.onchange=()=>{row.value=select.value;show()};show()});
row.oninput=show;document.querySelector('#prev').onclick=()=>{row.value=Math.max(0,+row.value-1);show()};
document.querySelector('#next').onclick=()=>{row.value=Math.min(total-1,+row.value+1);show()};
</script>'''

def serve(data,output,port):
    report=inspect(data,output,0);data=data.resolve();groot=report['model']=='g1'
    rows=[json.loads(line) for line in (data/('samples.jsonl' if groot else 'demonstrations.jsonl')).open()]
    if not groot:
        conditions=json.loads((data/'study_protocol.json').read_text())['demonstration_conditions']
        accepted={r['episode'] for r in json.loads((data/'summary.json').read_text())['results'] if r['teacher_success']}
        for row in rows:
            row['split']=conditions[row['episode']]['split']
            row['teacher_success']=row['episode'] in accepted
    root=data
    if groot and json.loads((data/'manifest.json').read_text()).get('image_root')!='dataset':root=ROOT
    episodes={}
    for i,r in enumerate(rows):episodes.setdefault(r['episode'],i)
    def images(r):return [r['image']] if groot else [r['images'][k] for k in ('image','image2')]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            parsed=urlparse(self.path);query=parse_qs(parsed.query)
            try:
                mime='application/json; charset=utf-8'
                if parsed.path=='/':body=HTML.encode();mime='text/html; charset=utf-8'
                elif parsed.path=='/meta':body=json.dumps(dict(rows=len(rows),model=report['model'],path=str(data),episodes=[dict(episode=k,index=v) for k,v in episodes.items()])).encode()
                elif parsed.path in ('/row','/image'):
                    i=int(query['i'][0])
                    if not 0<=i<len(rows):raise ValueError('Invalid row')
                    if parsed.path=='/row':body=json.dumps(dict(row=rows[i],images=images(rows[i]))).encode()
                    else:
                        j=int(query['j'][0]);names=images(rows[i])
                        if not 0<=j<len(names):raise ValueError('Invalid image')
                        path=(root/names[j]).resolve();path.relative_to(root.resolve())
                        body=path.read_bytes();mime='image/png' if path.suffix.lower()=='.png' else 'image/jpeg'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (ValueError,KeyError,IndexError,OSError):self.send_error(400,'Invalid dataset row/image')
    print(f'Open http://127.0.0.1:{port} (use SSH forwarding for Brev). Ctrl+C closes the viewer.',flush=True)
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--port',type=int,default=8879)
    a=p.parse_args();serve(a.data,a.output,a.port)
