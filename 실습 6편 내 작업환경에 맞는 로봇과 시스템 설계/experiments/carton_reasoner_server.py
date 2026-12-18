"""Local Cosmos inference and independent RGB baseline for the carton cell."""
import argparse,base64,hashlib,io,json,re,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--model',required=True)
p.add_argument('--calibration',required=True);p.add_argument('--output',required=True)
p.add_argument('--port',type=int,default=18768)
p.add_argument('--protocol',choices=['direct','facts','facts_v2','facts_v3','facts_v4'],default='direct');p.add_argument('--prompt-file',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.carton_vision import CartonBaseline
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
baseline=CartonBaseline(a.calibration)
(out/'baseline.json').write_text(json.dumps(baseline.manifest(),indent=2))
prompt=('Inspect the single cardboard shipping carton at the center of this conveyor image. '
        'A GOOD carton has a closed flat lid with a sealing strip and intact straight upper edges. '
        'A DEFECTIVE carton has either open flaps with a visible open interior, or torn ragged upper edges, '
        'a crushed lid, or visible abrasion damage. Printed shipping labels and barcodes are normal. '
        'Base the decision only on visible evidence. If the carton is hidden or evidence is insufficient, '
        'return uncertain. Return one JSON object with decision (good, defect, uncertain), '
        'defect_type (none, open, worn, unknown), and a short visible-evidence reason.')
if a.protocol=='facts':
    prompt=('Describe only the visible geometry of the central cardboard carton in this conveyor image. '
            'Do not decide shipping quality. Return one JSON object using exactly these fields and values: '
            'carton_visible (true or false), lid_state (closed_flat, open_flaps, crushed, or unknown), '
            'edge_state (intact, torn, scuffed, or unknown), evidence (a brief visual description). '
            'Flaps sticking outward or an exposed interior mean open_flaps even if the cardboard is intact. '
            'Jagged missing pieces of the upper wall mean torn. A sealing strip on a flat closed top means '
            'closed_flat. A shipping label or barcode does not establish lid closure or edge integrity. '
            'If an occluder hides the carton, set carton_visible false and both states unknown.')
if a.protocol=='facts_v2':
    prompt=('Describe what is actually visible in this image. The image may contain a package, machinery, '
            'an obstruction, or no identifiable object. Do not assume a package is present. '
            'First identify the visible scene without using an expected task to fill in missing content. '
            'Then, ONLY if a cardboard package can actually be seen, inspect its top and edges. '
            'Use this JSON schema: image_content (short factual description), carton_visible (true or false), '
            'lid_state (closed_flat, open_flaps, crushed, unknown), edge_state (intact, torn, scuffed, unknown), '
            'evidence (specific visible details). A featureless or obstructed image has carton_visible false '
            'and unknown lid/edge states. Do not invent a lid, label, barcode or edges that cannot be seen. '
            'For a visible package, an exposed interior or protruding flaps means open_flaps; jagged missing '
            'wall pieces mean torn; a dented or collapsed top means crushed. Printed labels are not evidence '
            'of intact packaging. If the top or edges cannot be assessed, use unknown for that field.')
if a.protocol=='facts_v3':
    prompt=('Describe only visible packaging geometry. Do not assume a package is present and do not infer '
            'missing details. Inspect the TOP CLOSURE and SIDE WALLS separately. Return one JSON object: '
            'image_content (one short sentence), carton_visible (true or false), '
            'lid_state (closed_flat, open_flaps, crushed, unknown), edge_state (intact, torn, scuffed, unknown), '
            'evidence (specific visible details, at most two sentences). '
            'A flat continuous top is closed_flat. Separated or lifted TOP flaps exposing an opening in the TOP '
            'mean open_flaps. A hole, missing cardboard, or jagged break in a SIDE WALL means torn, even if '
            'the top is closed. Seeing the interior through a SIDE WALL hole does not by itself mean the lid '
            'is open. Report both top and side findings independently. Abraded cardboard means scuffed; '
            'printed labels are not damage. An occluded or featureless image has carton_visible false '
            'and unknown states. If a visible package surface cannot be assessed, use unknown for that field.')
if a.protocol=='facts_v4':
    prompt=('Inspect only visible geometry of the central shipping carton. Report the TOP, SIDE WALLS and EDGES '
            'independently. Do not infer hidden surfaces. Return only one concise JSON object with these fields: '
            'carton_visible (true or false), lid_state (closed_flat, open_flaps, crushed, unknown), '
            'wall_state (intact, opening, unknown), edge_state (intact, torn, scuffed, unknown), '
            'evidence (at most two short sentences). '
            'wall_state is opening when a visible hole, cutout, puncture or missing side-wall material exposes '
            'the interior, even if the opening has clean edges or seems intentional. Describe this geometry '
            'without judging whether the cutout is acceptable. A label or printed marking is not a hole. '
            'A continuous flat TOP is closed_flat; raised or separated TOP flaps mean open_flaps. Seeing an '
            'interior through a SIDE hole does not mean the TOP is open. Report torn or scuffed borders separately. '
            'If no carton can be identified, carton_visible is false and all states are unknown. If a surface '
            'cannot be assessed, its state is unknown. Do not invent hidden geometry.')
def current_prompt():
    value=a.prompt_file.read_text().strip() if a.prompt_file else prompt
    if not value or len(value)>16000:raise ValueError('Prompt must contain 1..16000 characters')
    return value,hashlib.sha256(value.encode()).hexdigest()
current_prompt()  # Validate the selected file before loading GPU weights.
import torch
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
torch.set_num_threads(8)
start=time.monotonic()
processor=AutoProcessor.from_pretrained(a.model,local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model,local_files_only=True,
        torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
load_s=time.monotonic()-start
multi_views=['front_left','top','front_right','rear_right','rear_left']
multi_prompt=(
    'Inspect these five photographs of the SAME shipping carton, taken from different camera poses. '
    'The view names describe camera position, not carton condition. Judge the carton jointly from the images. '
    'A GOOD shipping carton has a closed flat top, intact side walls and intact edges. A visible open top, '
    'hole through a side wall, missing cardboard, torn edge or crushed surface makes it DEFECTIVE. '
    'Perspective and shadows on the outside of a closed box must not be confused with open flaps or an interior. '
    'Use the top view to assess the top closure and the oblique views to assess side walls. '
    'A side-wall hole does not imply that the top is open. An intact-looking face cannot cancel a real hole '
    'visible on another face. Do not invent hidden damage or trust a label as proof of quality. '
    'If the visible evidence is contradictory or insufficient, return uncertain. '
    'Return ONLY one JSON object: decision (good, defect, uncertain), '
    'defect_type (none, open_top, wall_hole, torn, crushed, unknown), '
    'evidence_views (list of view names that support the decision), reason (at most two short sentences).')
log=(out/'inference.jsonl').open('w',buffering=1)
manifest={'model':a.model,'model_load_s':load_s,'prompt':prompt,'max_new_tokens':256,
          'protocol':a.protocol,
          'do_sample':False,'device':'cuda','dtype':'bfloat16','attention':'sdpa',
          'request_fields':['png_base64'],'ground_truth_sent_to_model':False,
          'multi_view_protocol':'facts_multiview_v1','multi_view_prompt':multi_prompt,'multi_view_order':multi_views}
(out/'model.json').write_text(json.dumps(manifest,indent=2))
class Handler(BaseHTTPRequestHandler):
    def respond(self,status,result):
        body=json.dumps(result).encode();self.send_response(status)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
        self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if self.path=='/health':self.respond(200,{'ready':True,'model_loaded':True,
            'model':a.model,'calibration':a.calibration,'protocol':a.protocol,
            'multi_view_protocol':'facts_multiview_v1',
            'baseline':baseline.manifest()})
        else:self.respond(404,{'error':'unknown endpoint'})
    def do_POST(self):
        try:
            if self.path=='/inspect-multiview':
                self.multi_view();return
            if self.path!='/inspect':self.respond(404,{'error':'unknown endpoint'});return
            length=int(self.headers['Content-Length'])
            if not 0<length<8_000_000:raise ValueError('invalid image payload size')
            request=json.loads(self.rfile.read(length))
            if set(request)!={'png_base64'}:raise ValueError('Only image bytes are accepted')
            payload=base64.b64decode(request['png_base64'],validate=True)
            image=Image.open(io.BytesIO(payload)).convert('RGB')
            base_start=time.monotonic();cv=baseline.predict(image);cv_s=time.monotonic()-base_start
            request_prompt,prompt_sha=current_prompt()
            messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':request_prompt}]}]
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=[image],return_tensors='pt').to('cuda')
            torch.cuda.synchronize();start=time.monotonic()
            with torch.inference_mode():ids=model.generate(**inputs,max_new_tokens=256,do_sample=False)
            torch.cuda.synchronize();latency=time.monotonic()-start
            raw=processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
            parsed=None
            for candidate in re.findall(r'\{[^{}]*\}',raw):
                try:
                    value=json.loads(candidate)
                    if a.protocol=='direct' and value.get('decision') in {'good','defect','uncertain'}:parsed=value
                    if a.protocol.startswith('facts') and type(value.get('carton_visible')) is bool and \
                       value.get('lid_state') in {'closed_flat','open_flaps','crushed','unknown'} and \
                       value.get('edge_state') in {'intact','torn','scuffed','unknown'}:
                        lid=value['lid_state'];edge=value['edge_state'];wall=value.get('wall_state')
                        if a.protocol=='facts_v4' and wall not in {'intact','opening','unknown'}:continue
                        if not value['carton_visible']:decision='uncertain'
                        elif lid in {'open_flaps','crushed'} or edge in {'torn','scuffed'} or wall=='opening':decision='defect'
                        elif lid=='closed_flat' and edge=='intact' and (a.protocol!='facts_v4' or wall=='intact'):decision='good'
                        else:decision='uncertain'
                        parsed={'decision':decision,'observed_facts':value,
                                'decision_source':'explicit quality rules applied to model visual facts'}
                except json.JSONDecodeError:pass
            parsed=parsed or {'decision':'uncertain','defect_type':'unknown','reason':'invalid_model_response'}
            result={'image_sha256':hashlib.sha256(payload).hexdigest(),'model':parsed,'raw_output':raw,
                    'protocol':a.protocol,'prompt_sha256':prompt_sha,'prompt':request_prompt,
                    'baseline':cv,'model_latency_s':latency,'baseline_latency_s':cv_s,
                    'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            log.write(json.dumps(result)+'\n');self.respond(200,result)
        except Exception as exc:
            log.write(json.dumps({'error':repr(exc)})+'\n');self.respond(500,{'error':repr(exc)})

    def multi_view(self):
        length=int(self.headers['Content-Length'])
        if not 0<length<24_000_000:raise ValueError('invalid multi-view payload size')
        request=json.loads(self.rfile.read(length))
        if set(request)!={'images'}:raise ValueError('Only named RGB image bytes are accepted')
        items=request['images']
        if len(items)!=5 or {r.get('view') for r in items}!=set(multi_views):
            raise ValueError('Five distinct declared camera views required')
        if any(set(r)!={'view','png_base64'} for r in items):raise ValueError('Unexpected image fields')
        items=sorted(items,key=lambda r:multi_views.index(r['view']))
        images=[];hashes={};content=[]
        for item in items:
            payload=base64.b64decode(item['png_base64'],validate=True)
            images.append(Image.open(io.BytesIO(payload)).convert('RGB'))
            hashes[item['view']]=hashlib.sha256(payload).hexdigest()
            content.extend([{'type':'text','text':'Camera view: '+item['view']},
                            {'type':'image'}])
        content.append({'type':'text','text':multi_prompt})
        text=processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        inputs=processor(text=[text],images=images,return_tensors='pt').to('cuda')
        torch.cuda.synchronize();start=time.monotonic()
        with torch.inference_mode():ids=model.generate(**inputs,max_new_tokens=384,do_sample=False)
        torch.cuda.synchronize();latency=time.monotonic()-start
        raw=processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        parsed=None
        for candidate in re.findall(r'\{[^{}]*\}',raw):
            try:
                value=json.loads(candidate)
                views=value.get('evidence_views')
                if (value.get('decision') in {'good','defect','uncertain'}
                        and isinstance(views,list) and views and all(v in multi_views for v in views)
                        and isinstance(value.get('reason'),str)):
                    parsed=value
            except json.JSONDecodeError:pass
        parsed=parsed or {'decision':'uncertain','reason':'invalid_model_response','evidence_views':[]}
        result={'image_sha256_by_view':hashes,'model':parsed,'raw_output':raw,
                'protocol':'facts_multiview_v1','model_latency_s':latency,
                'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'input_image_count':len(images),'ground_truth_sent_to_model':False}
        log.write(json.dumps(result)+'\n');self.respond(200,result)
server=HTTPServer(('127.0.0.1',a.port),Handler)
(out/'ready.json').write_text(json.dumps({'ready':True,'port':a.port,'model_load_s':load_s}))
print(f'Carton Cosmos ready on localhost:{a.port}',flush=True)
server.serve_forever()
