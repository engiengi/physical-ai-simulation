"""Passive industrial cable protectors; no locomotion-policy overrides."""
from pxr import UsdGeom, UsdPhysics, UsdShade, Gf
from factory.layout_assets import Assets


def install_patrol_thresholds(stage, profile):
    art = Assets(stage)
    rubber = art.material('PatrolCableRubber', (.035, .04, .045), roughness=.9)
    yellow = art.material('PatrolCableYellow', (.95, .62, .025), roughness=.8)
    installed = []
    crate_material=art.material('PatrolTemporaryCrate',(.40,.27,.13),roughness=.9)
    for i,row in enumerate(profile.get('route_obstacles',[])):
        x,y=row['center_xy'];sx,sy,sz=row['size_m']
        art.box(f'/World/PatrolTemporaryObstacles/Crate_{i}',[x,y,sz/2],[sx,sy,sz],crate_material,True)
    for i, row in enumerate(profile.get('cable_protectors', [])):
        x, y = row['center_xy']
        half_width, half_length, height = row['width_m']/2, row['length_m']/2, row['height_m']
        top = row['flat_top_length_m']/2
        cross_section = [(-half_length, 0.), (-top, height), (top, height), (half_length, 0.)]
        path = f'/World/PatrolCableProtectors/Protector_{i}'
        mesh = UsdGeom.Mesh.Define(stage, path)
        points = [(x+side*half_width, y+dy, z+.002) for side in [-1, 1] for dy, z in cross_section]
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([4]*6)
        mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7,
                                         0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        mesh.CreateSubdivisionSchemeAttr('none')
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(rubber)
        # Yellow modular lids are real visible geometry, without extra collision
        # ridges that would change the declared traversal height.
        for j in range(5):
            art.box(path+f'/Lid_{j}', [x-half_width+(j+.5)*row['width_m']/5, y, height+.002],
                    [row['width_m']/5-.035, 2*top-.015, .002], yellow)
        installed.append({'path': path, **row, 'kind': 'passive low cable protector',
                          'policy_changed': False})
    return installed
