"""Industrial carrier skin; the existing load-bearing tray remains unchanged."""
import hashlib
import json


def chamfered_box(size, bevel=.002):
    """Closed, flat-shaded mesh with clipped corners and bevelled edges."""
    x, y, z = (float(v)/2 for v in size)
    if not 0 < bevel < min(x, y, z):
        raise ValueError('Bevel must fit inside the box')
    points = []
    for height, inset in ((-z, bevel), (-z+bevel, 0), (z-bevel, 0), (z, bevel)):
        a, b = x-inset, y-inset
        corner = bevel
        points.extend([(a-corner,-b,height),(a,-b+corner,height),(a,b-corner,height),
                       (a-corner,b,height),(-a+corner,b,height),(-a,b-corner,height),
                       (-a,-b+corner,height),(-a+corner,-b,height)])
    faces = [list(reversed(range(8))), list(range(24,32))]
    for ring in range(3):
        for i in range(8):
            j = (i+1)%8
            faces.append([ring*8+i,ring*8+j,(ring+1)*8+j,(ring+1)*8+i])
    return points, faces


def carrier_physics(stage):
    """Hash physical geometry, transforms, mass and physics material, not colour."""
    from pxr import Usd, UsdGeom
    records = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not (path == '/World/Spot/base' or path.startswith('/World/Spot/base/Tray')
                or path.startswith('/World/Friction')):
            continue
        attrs = [(a.GetName(), str(a.Get())) for a in prim.GetAttributes()
                 if a.GetName().startswith(('physics:', 'physx', 'xformOp:'))
                 or a.GetName() in ('size', 'radius', 'height', 'axis')]
        records.append((path, str(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)),
                        attrs, list(prim.GetAppliedSchemas()),
                        [(r.GetName(),str(r.GetTargets())) for r in prim.GetRelationships()
                         if 'physics' in r.GetName().lower()]))
    return hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()


def install(stage, center, style='industrial'):
    from pxr import Gf, UsdGeom, UsdPhysics
    from factory.layout_assets import Assets
    if style not in ('basic', 'industrial'):
        raise ValueError('Unknown carrier style')
    before = carrier_physics(stage)
    root = '/World/Spot/base/CarrierSkin'
    if stage.GetPrimAtPath(root):
        raise ValueError('Carrier already installed')
    if style == 'industrial':
        # Visibility affects rendering only. Keep all seven existing collision
        # shapes, friction, mass, COM and inertia. No extra contact surfaces.
        for name in ('Floor','Front','Rear','Left','Right','Mountm1','Mount1'):
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/Spot/base/Tray'+name)).MakeInvisible()
        UsdGeom.Xform.Define(stage,root)
        art = Assets(stage)
        graphite = art.material('CarrierGraphite',(.085,.105,.12),.45,.38)
        silver = art.material('CarrierAluminium',(.46,.50,.53),.78,.30)
        rubber = art.material('CarrierLinerGreen',(.055,.23,.13),0.,.88)
        black = art.material('CarrierPolymer',(.023,.028,.033),.05,.65)
        marker = art.material('CarrierMarker',(.77,.51,.055),.1,.5)
        cx,cy,cz = map(float,center)
        def piece(name, offset, size, material, bevel=.001):
            mesh=UsdGeom.Mesh.Define(stage,root+'/'+name)
            points,faces=chamfered_box(size,bevel)
            mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
            mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);mesh.CreateSubdivisionSchemeAttr('none')
            mesh.AddTranslateOp().Set(Gf.Vec3d(cx+offset[0],cy+offset[1],cz+offset[2]))
            art.bind(mesh.GetPrim(),material)
        piece('Undertray',[0,0,-.002],[.34,.30,.012],graphite,.002)
        piece('ReplaceableLiner',[0,0,.0055],[.327,.287,.001],rubber,.0002)
        # Folded metal walls, rolled rim, replaceable outer bump strips.
        for side,sign in [('Left',1),('Right',-1)]:
            piece(side+'Wall',[0,sign*.15,.0275],[.34,.012,.055],graphite,.002)
            piece(side+'Rim',[0,sign*.15,.0515],[.326,.013,.007],silver,.0015)
            piece(side+'Inset',[0,sign*.1563,.028],[.238,.0015,.028],black,.0003)
            for j,x in enumerate((-.145,.145)):
                piece(side+f'Corner{j}',[x,sign*.157,.026],[.020,.005,.045],silver,.001)
                bolt=art.cylinder(root+'/'+side+f'Bolt{j}',[cx+x,cy+sign*.160,cz+.027],.004,.002,silver)
                UsdGeom.Xformable(bolt).AddRotateXOp().Set(90.)
            for j,x in enumerate((-.105,.105)):
                piece(side+f'Latch{j}',[x,sign*.159,.026],[.012,.005,.021],silver,.001)
        for side,sign in [('Front',1),('Rear',-1)]:
            piece(side+'Wall',[sign*.17,0,.0275],[.012,.30,.055],graphite,.002)
            piece(side+'Rim',[sign*.17,0,.0515],[.013,.30,.007],silver,.0015)
            for j,y in enumerate((-.10,.10)):
                piece(side+f'VisibilityStrip{j}',[sign*.1763,y,.030],[.0015,.036,.010],marker,.0003)
        for j,y in enumerate((-.09,.09)):
            piece(f'Saddle{j}',[0,y,-.025],[.22,.025,.05],graphite,.003)
            piece(f'MountRail{j}',[0,y,-.044],[.25,.034,.012],silver,.002)
        art.label(root+'/CarrierLabel','SCRAP / 01',[cx,cy-.1575,cz+.028],.135,.022,color=(15,20,24))
    after = carrier_physics(stage)
    visual_prims=[p for p in stage.Traverse() if str(p.GetPath()).startswith(root)]
    if before != after or any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI) for p in visual_prims):
        raise RuntimeError('Carrier appearance changed physics')
    return dict(style=style,physics_unchanged=before==after,physics_sha256_before=before,
                physics_sha256_after=after,visual_prims=len(visual_prims),added_mass_kg=.45,
                description='chamfered metal body, rim, green liner, latches and bolted mounting rails')
