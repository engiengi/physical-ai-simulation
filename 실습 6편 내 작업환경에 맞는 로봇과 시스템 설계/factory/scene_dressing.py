"""Optional visual equipment, separate from task geometry and physics.

No collider, robot pose, task camera, light or existing material is modified.
"""
ROOT = '/World/FactoryDressing'


def install(stage, style='industrial'):
    from pxr import UsdGeom, UsdPhysics, Sdf
    from factory.layout_assets import Assets
    if style not in ('baseline', 'industrial', 'industrial_detail'):
        raise ValueError('Unknown scene dressing style')
    if style == 'baseline':
        return {'style': style, 'added_prims': 0, 'physics_modified': False}
    if stage.GetPrimAtPath(ROOT):
        raise ValueError('Factory dressing already installed')
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    root.CreateAttribute('factory:visualOnly', Sdf.ValueTypeNames.Bool).Set(True)
    art = Assets(stage)
    steel = art.material('DressingSteel', (.25, .29, .32), .65, .38)
    paint = art.material('DressingLightPaint', (.61, .65, .67), .12, .58)
    dark = art.material('DressingRubber', (.035, .043, .05), .05, .75)
    yellow = art.material('DressingSafetyYellow', (.82, .55, .055), .05, .65)
    green = art.material('DressingIndicatorGreen', (.04, .42, .12), .05, .45)
    # Under-belt equipment stays within the existing belt footprint. Leave
    # the top/contact surface and both handoff ends exactly as authored.
    for i, x in enumerate((-2., 0., 2.)):
        prefix = ROOT + f'/Conveyor_{i}'
        art.box(prefix+'/DriveHousing', [x+.43, -1.99, .65], [.29, .31, .22], steel)
        for j in range(6):
            art.box(prefix+f'/CoolingFin_{j}', [x+.33+j*.038, -2.155, .65], [.012, .025, .19], dark)
        art.box(prefix+'/ServiceRail', [x, -1.72, .50], [1.76, .045, .055], steel)
        for j in range(5):
            art.box(prefix+f'/CableSupport_{j}', [x-.68+j*.34, -1.72, .55], [.02, .065, .065], steel)
    # Cabinet is outside the source shelf, picking nest, loading dock and
    # Spot corridor (y < -3.7). This is illustrative equipment, not a barrier.
    art.box(ROOT+'/Cabinet', [.8, -.70, .68], [.64, .35, 1.30], paint)
    art.box(ROOT+'/CabinetDoor', [.8, -.884, .70], [.57, .015, 1.16], steel)
    art.box(ROOT+'/CabinetHandle', [1.02, -.905, .72], [.018, .025, .18], dark)
    art.box(ROOT+'/CabinetDisplay', [.72, -.901, 1.03], [.29, .012, .17], dark)
    for j in range(5):
        art.box(ROOT+f'/CabinetVent_{j}', [.8, -.901, .30+j*.027], [.38, .012, .008], dark)
    art.cylinder(ROOT+'/BeaconStem', [1., -.7, 1.42], .018, .18, steel)
    art.cylinder(ROOT+'/Beacon', [1., -.7, 1.56], .045, .10, green)
    # Paint is visual only, not a map or collision boundary.
    for suffix, y in [('Outer', -5.30), ('Inner', -3.65)]:
        art.box(ROOT+'/Lane'+suffix, [.3, y, .008], [8.4, .045, .003], yellow)
    for i in range(8):
        art.box(ROOT+f'/LaneDash_{i}', [-3.2+i, -5.11, .009], [.34, .025, .003], paint)
    if style=='industrial_detail':
        # Equipment skins stay outside the live belt top, robot workspaces and
        # service corridor. They are not barriers or robot-interaction objects.
        blue=art.material('DressingMachineBlue',(.035,.12,.22),.45,.38)
        chrome=art.material('DressingBolt',(.55,.58,.60),.85,.23)
        for i,x in enumerate((-2.,0.,2.)):
            prefix=ROOT+f'/MachineBase_{i}'
            art.box(prefix+'/Skirt',[x,-1.99,.36],[1.72,.43,.49],blue)
            art.box(prefix+'/AccessDoor',[x,-2.215,.40],[1.10,.012,.30],paint)
            art.box(prefix+'/DoorGap',[x,-2.223,.40],[.008,.004,.28],dark)
            for dx in (-.50,.50):
                art.box(prefix+('/HandleL' if dx<0 else '/HandleR'),[x+dx,-2.24,.43],[.016,.025,.10],dark)
            for j in range(9):
                art.box(prefix+f'/Vent_{j}',[x-.32+j*.08,-2.225,.28],[.055,.008,.012],dark)
            for j,dx in enumerate((-.80,.80)):
                art.cylinder(prefix+f'/Foot_{j}',[x+dx,-2.,.08],.065,.06,chrome)
            art.box(prefix+'/CableTray',[x,-1.70,.42],[1.80,.09,.07],steel)
            for j in range(12):
                art.box(prefix+f'/TraySlot_{j}',[x-.77+j*.14,-1.65,.43],[.075,.006,.025],dark)
        for i,x in enumerate((-.35,.35)):
            prefix=ROOT+f'/ControlRack_{i}'
            art.box(prefix+'/Housing',[x,.0,.80],[.60,.40,1.52],paint)
            art.box(prefix+'/Door',[x,-.208,.82],[.54,.015,1.36],steel)
            art.box(prefix+'/Handle',[x+.19,-.23,.85],[.02,.025,.16],dark)
            art.box(prefix+'/Display',[x-.02,-.224,1.21],[.32,.015,.20],dark)
            for j in range(5):
                art.box(prefix+f'/Vent_{j}',[x,-.224,.30+j*.032],[.38,.008,.009],dark)
        art.label(ROOT+'/CellIdentity','CELL 01 / INSPECT - LOAD',[-.25,-.23,1.72],2.0,.22)
        art.label(ROOT+'/Maintenance','SERVICE ACCESS',[.8,-.92,.13],.55,.10)
    prims = [p for p in stage.Traverse() if str(p.GetPath()).startswith(ROOT+'/')]
    if any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims):
        raise RuntimeError('Visual dressing must not introduce physics')
    return {'style': style, 'root': ROOT, 'added_prims': len(prims),
            'physics_modified': False, 'task_transforms_modified': False,
            'description': 'under-belt drives, cable supports, control cabinet, service-lane paint'
                           + ('; machine skins and rear control racks' if style=='industrial_detail' else '')}


def physics_signature(stage):
    """Hash existing physics attributes and world transforms before/after decor."""
    import hashlib
    from pxr import Usd, UsdGeom, UsdPhysics
    records = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint):
            records.append((str(prim.GetPath()), str(cache.GetLocalToWorldTransform(prim)),
                            [(a.GetName(), str(a.Get())) for a in prim.GetAttributes()]))
    return hashlib.sha256(repr(records).encode()).hexdigest()
