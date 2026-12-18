"""COCO person detector. No appearance-based suspicion or simulator labels."""
import base64,io,json,time
from http.server import BaseHTTPRequestHandler,HTTPServer
import torch
from PIL import Image
from torchvision.models.detection import ssdlite320_mobilenet_v3_large,SSDLite320_MobileNet_V3_Large_Weights
torch.set_num_threads(4)
weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
model=ssdlite320_mobilenet_v3_large(weights=weights).eval()
transform=weights.transforms()
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body=json.dumps({'service':'physical_ai_factory_person','ready':True}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
    def do_POST(self):
        try:
            r=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            image=Image.open(io.BytesIO(base64.b64decode(r['image']))).convert('RGB')
            start=time.perf_counter()
            with torch.inference_mode():pred=model([transform(image)])[0]
            persons=[{'box':b.tolist(),'score':float(s)} for b,s,c in zip(pred['boxes'],pred['scores'],pred['labels']) if int(c)==1 and s>.45]
            body=json.dumps({'persons':persons,'latency_ms':1000*(time.perf_counter()-start),
                             'model':'torchvision SSDLite320 MobileNetV3 COCO_V1'}).encode()
            self.send_response(200)
        except Exception as exc:
            self.send_response(500);body=json.dumps({'error':repr(exc)}).encode()
        self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
server=HTTPServer(('127.0.0.1',18766),Handler)
print('Person detector ready on 18766',flush=True);server.serve_forever()
