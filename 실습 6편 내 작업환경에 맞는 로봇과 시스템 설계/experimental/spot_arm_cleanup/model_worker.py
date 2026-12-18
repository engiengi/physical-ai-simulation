"""Bounded ER2 worker on the host; API key stays in existing local .env."""
import argparse,base64,json,os,sys,time,io
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--seconds',type=int,default=1200);a=p.parse_args()
root=Path(__file__).resolve().parent;workspace=root.parents[2];sys.path.insert(0,str(workspace/'실습 4편 Embodied Reasoning을 로봇 행동으로 연결하기/Gemini 로봇 실행'/'src'))
from app import client,redact
from protocol import response_text
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
api=client();out=root/'outputs'/a.run;started=time.monotonic();seen=set();history=[]
def tool(name,description,properties,required):return dict(type='function',name=name,description=description,parameters=dict(type='object',properties=properties,required=required))
point={'type':'array','items':{'type':'number'}};obs={'type':'string'}
tools=[tool('set_speed','Set walking speed scale; affects subsequent moves.',{'scale':{'type':'number','minimum':0.25,'maximum':1}},['scale']),
       tool('move_base','Stow arm and walk/turn relative to the current pose inside the small surveyed practice area. Never use near the bin.',{'direction':{'type':'string','enum':['forward','backward','left','right','turn_left','turn_right']},'distance_m':{'type':'number','minimum':0.05,'maximum':0.3},'angle_deg':{'type':'number','minimum':1,'maximum':30}},['direction']),
       tool('observe','Request fresh front and back-tray images.',{},[]),
       tool('approach_scrap','Move a short distance toward a visible floor scrap, park, and obtain a NEW image before collecting. Uses the selected FRONT pixel and depth.',{'observation_id':obs,'point':point},['observation_id','point']),
       tool('collect','Pick the selected floor scrap into the tray on the back.',{'observation_id':obs,'point':point,'slot':{'type':'string','enum':['front','rear']}},['observation_id','point']),
       tool('move_to_area','Walk to a listed cleanup survey area, then obtain a fresh image.',{'area':{'type':'string','enum':['A','B']}},['area']),
       tool('go_to_bin','Stow arm and walk to the nearby surveyed recycling-bin dock.',{},[]),
       tool('unload','Pick the selected item from the back tray and place in the blue recycling bin.',{'observation_id':obs,'point':point},['observation_id','point']),
       tool('finish','Report visually verified completion or a bounded failure.',{'success':{'type':'boolean'},'evidence':{'type':'string'}},['success','evidence'])]
task='''Clean the assigned small areas beside the factory line. Dropped scrap on the FLOOR may be
an orange plastic spool/cap or a tan packing protector. Pick it, store it in the GREEN tray on your back,
walk to the nearby BLUE waste bin, then unload the scrap into it. Leave the BLUE usable part on its workstation untouched.
Inspect the available_areas listed in each observation. When both A and B are available, use move_to_area to visit B
after A. The tray has two slots: front (nearest the arm mount) and rear (opposite end). Choose an empty slot via collect.slot.
Use the FRONT slot for area A and the REAR slot for area B, keeping the materials separated for unloading.
The host lists reserved_slots_from_commands, which records requested storage destinations, not ground-truth success.
Do not put a second area's item into an already reserved slot, even if the arm partially hides that slot.
Collect from both areas before going to the bin when there is room. Inspect images rather than assuming an area has scrap.
When A and B have both been visited and their scrap is in the tray, go directly to the bin. Revisit only if images show a missed pickup.
Once at the bin, unload each item with a fresh observation until the tray is empty. Finish after all listed areas are checked.
FRONT image is your forward/downward camera; CARGO image is an elevated oblique view of the green tray on your back.
Choose exactly ONE function call each turn. collect points are in FRONT; unload points are in CARGO.
Scrap positions vary between runs. A/B are survey locations, NOT known scrap positions. Select the visible scrap each time.
If collect reports that alignment is needed, call approach_scrap on that scrap in the fresh FRONT image.
After approach_scrap, reselect the scrap in the NEW image; never reuse a previous image's coordinates.
Points are [y,x], normalized 0..1000. Point at the visible TOP CENTER of the actual scrap, not the tray floor.
Use the exact observation_id supplied. collect is already a full grasp/store tool. go_to_bin is already a full navigation tool.
Motor completion does not prove a successful grasp: check the next images. If the first grasp misses and scrap is still
on the floor, collect again using the fresh image. Never go_to_bin with an empty tray. At most six collect attempts.
Once at the bin, inspect CARGO and use unload with a fresh cargo point. Then verify the FRONT bin is occupied and CARGO empty.
Do not call collect on the blue bin or on a table. Do not invent extra objects. Finish with false if recovery is impossible.
You choose the task progression from images; the controller validates safety and executes motions. No scene truth is provided.
depth_inventory contains connected components measured ABOVE the support surface from current depth.
Floor paint, arrows and lettering lie on the ground; a light/white raised packing protector is still scrap.
Inspect every floor candidate before leaving an area. The candidates are geometric proposals, not semantic ground truth.
Their point_yx values are in the FULL original image coordinates. Additional crops only magnify those same pixels.
floor_clear_observations records depth-verified empty floor views; visiting alone is not cleanup completion.
If an empty grasp is reported, use a NEW image to select and retry the material, keeping its reserved slot.
'''
while time.monotonic()-started<a.seconds:
    status=out/'status.json'
    if status.exists() and json.loads(status.read_text()).get('stage') in ('completed','failed'):break
    for request in sorted((out/'requests').glob('*.json')):
        if request.stem in seen:continue
        seen.add(request.stem);data=json.loads(request.read_text());oid=data['observation_id']
        instruction=task
        if data.get('student_instruction'):
            instruction='''Execute ONLY the student's current instruction, then call finish with visual evidence. Do not automatically clean the entire factory.
Move_base is a bounded relative movement tool. set_speed changes the speed scale (0.25..1) for later walking.
For picking and placing, collect moves a visible floor scrap to the back tray; unload moves a tray item into the bin after go_to_bin.
Points are [y,x] normalized 0..1000 in FRONT for collect/approach_scrap and CARGO for unload. Always use a fresh observation_id.
Use observe after motion before claiming success. Tools may reject unsupported movements; explain the limit in finish rather than repeating.
Choose exactly ONE tool per turn. Tool completion is not proof that an object was transferred.
There is NO path planner or navigation tool for arbitrary visible shelves, machines, or distant destinations.
Do not substitute a turn or short move for a request to reach a shelf. For an unsupported destination, call finish
with success=false and explain the supported service-area relative moves and known collection bin in Korean.
For relative moves, use ONLY an explicit direction and distance/angle provided by the student. If absent, ask
for that missing information with finish; never invent 10 cm or 30 degrees. move_base distance is 5..30 cm,
turn is 1..30 degrees, and all goals must remain within 35 cm of the surveyed service-area origin.
Use Korean for finish.evidence. Student instruction: '''+data['student_instruction']
        recent=[row for row in history if row.get('command_id')==data.get('command_id')]
        parts=[{'type':'text','text':instruction+'\nCurrent observation: '+json.dumps(data)+'\nRecent tools: '+json.dumps(recent[-10:])}]
        for name,path in data['images'].items():
            parts.append({'type':'text','text':name.upper()+' camera'})
            parts.append({'type':'image','data':base64.b64encode((out/path).read_bytes()).decode(),'mime_type':'image/png'})
        from PIL import Image
        for name,view in [('floor','front'),('cargo','cargo')]:
            if name=='floor' and data['current_area']=='bin':continue
            for idx,candidate in enumerate(data.get('depth_inventory',{}).get(name,{}).get('candidates',[])[:4]):
                original=Image.open(out/data['images'][view]);x,y,w,h=candidate['bbox_xywh']
                pad=max(16,max(w,h)//2)
                crop=original.crop((max(0,x-pad),max(0,y-pad),min(original.width,x+w+pad),min(original.height,y+h+pad)))
                crop.thumbnail((320,320));buffer=io.BytesIO();crop.save(buffer,format='PNG')
                parts.append({'type':'text','text':f'{name} depth proposal {idx+1}, magnified for recognition. Use FULL-image point_yx {candidate["point_yx"]}; do not output crop coordinates.'})
                parts.append({'type':'image','data':base64.b64encode(buffer.getvalue()).decode(),'mime_type':'image/png'})
                crop.save(out/'observations'/f'{oid}_{name}_candidate_{idx+1}.png')
        try:
            call_started=time.monotonic()
            response=api.interactions.create(model='gemini-robotics-er-2-preview',input=parts,tools=tools,
                generation_config={'thinking_level':'medium','max_output_tokens':2048})
            raw=response.model_dump(mode='json');steps=raw.get('outputs',raw.get('steps',[]));calls=[]
            for item in steps:
                if item.get('type')=='function_call':
                    args=item.get('arguments',{});args=json.loads(args) if isinstance(args,str) else args
                    calls.append({'name':item['name'],'arguments':args})
            answer={'calls':calls,'text':response_text(raw,calls),'model':'gemini-robotics-er-2-preview',
                    'api_wall_seconds':time.monotonic()-call_started,'raw':raw}
            history.append({'command_id':data.get('command_id'),'observation_id':oid,'calls':calls,'feedback':data['feedback']})
        except Exception as exc:answer={'error':redact(exc)}
        write(out/'responses'/f'{oid}.json',answer)
        print(f'ER2 {oid}: '+json.dumps(answer.get('calls',answer.get('error')),ensure_ascii=False),flush=True)
    time.sleep(.25)
print('ER2 worker stopped',flush=True)
