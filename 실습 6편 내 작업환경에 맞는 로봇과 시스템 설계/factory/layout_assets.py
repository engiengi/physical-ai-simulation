"""Authored station accessories and physical carton variants for the official warehouse.

These are scene assets, not policies. Carton defects are geometry/material changes.
"""
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdPhysics, PhysxSchema


class Assets:
    def __init__(self, stage):
        self.stage = stage
        self.materials = {}
        self.products = []

    def material(self, name, color, metallic=0., roughness=.65, texture=None):
        if name in self.materials:return self.materials[name]
        path='/World/Looks/'+name
        mat=UsdShade.Material.Define(self.stage,path)
        shader=UsdShade.Shader.Define(self.stage,path+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
        if texture:
            reader=UsdShade.Shader.Define(self.stage,path+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
            tex=UsdShade.Shader.Define(self.stage,path+'/Texture');tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(texture))
            tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
            tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
            shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        self.materials[name]=mat
        return mat

    def bind(self, prim, material):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def box(self, path, pos, size, material, collision=False, rotation=None):
        obj=UsdGeom.Cube.Define(self.stage,path);obj.CreateSizeAttr(1.)
        xf=UsdGeom.Xformable(obj);xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
        if rotation is not None:xf.AddRotateXYZOp().Set(Gf.Vec3f(*map(float,rotation)))
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
        self.bind(obj.GetPrim(),material)
        if collision:UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        return obj.GetPrim()

    def cylinder(self,path,pos,radius,height,material,collision=False):
        obj=UsdGeom.Cylinder.Define(self.stage,path);obj.CreateRadiusAttr(radius);obj.CreateHeightAttr(height)
        obj.CreateAxisAttr('Z');UsdGeom.Xformable(obj).AddTranslateOp().Set(Gf.Vec3d(*pos))
        self.bind(obj.GetPrim(),material)
        if collision:UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        return obj.GetPrim()

    def panel(self,path,points,material,collision=False):
        mesh=UsdGeom.Mesh.Define(self.stage,path);mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([len(points)]);mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        uv=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying')
        uv.Set([(0,0),(1,0),(1,1),(0,1)][:len(points)])
        self.bind(mesh.GetPrim(),material)
        if collision:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        return mesh.GetPrim()

    def label(self,path,text,pos,width,height,color=(22,39,52),floor=False):
        # Deterministic printed signage, not synthetic experiment imagery.
        from PIL import Image,ImageDraw,ImageFont
        folder=Path('/factory/assets/signs');folder.mkdir(parents=True,exist_ok=True)
        name=path.rsplit('/',1)[-1];filename=folder/(name+'.png')
        image=Image.new('RGB',(1024,256),color);draw=ImageDraw.Draw(image)
        font_path='/factory/assets/fonts/DejaVuSans-Bold.ttf'
        try:font=ImageFont.truetype(font_path,66)
        except OSError as exc:raise RuntimeError('Bundled signage font missing') from exc
        draw.text((512,128),text,font=font,anchor='mm',fill=(243,244,235))
        draw.line((25,230,999,230),fill=(237,179,41),width=8)
        image.save(filename)
        mat=self.material('Sign_'+name,(1,1,1),texture=str(filename))
        x,y,z=pos
        points=[(x-width/2,y-height/2,z),(x+width/2,y-height/2,z),(x+width/2,y+height/2,z),(x-width/2,y+height/2,z)] if floor else [
            (x-width/2,y,z-height/2),(x+width/2,y,z-height/2),(x+width/2,y,z+height/2),(x-width/2,y,z+height/2)]
        return self.panel(path,points,mat)

    def carton(self, product_id, pos, variant='normal', size=(.16,.07,.11), dynamic=True):
        path='/World/Products/'+product_id
        prim=UsdGeom.Xform.Define(self.stage,path).GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim.CreateAttribute('factory:objectId',Sdf.ValueTypeNames.String).Set(product_id)
        prim.CreateAttribute('factory:groundTruth',Sdf.ValueTypeNames.String).Set(variant)
        # ID and truth are scene metadata; they must not be passed as inspection-model inputs.
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.12)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)
        paper=self.material('Kraft',(0.48,.29,.13),roughness=.94)
        inner=self.material('KraftInside',(.31,.17,.075),roughness=1.)
        tape=self.material('PaperTape',(.63,.46,.25),roughness=.76)
        edge=self.material('PaperFibre',(.72,.54,.31),roughness=1.)
        ink=self.material('CartonInk',(.055,.045,.025))
        white=self.material('ShippingLabel',(.88,.87,.79))
        length,width,height=size;t=.002
        self.box(path+'/Bottom',[0,0,t/2],[length,width,t],inner,True)
        for sign in [-1,1]:
            self.box(path+f'/End_{sign:+d}'.replace('+','p').replace('-','m'),[sign*(length-t)/2,0,height/2],[t,width,height],paper,True)
        self.box(path+'/Back',[0,(width-t)/2,height/2],[length,t,height],paper,True)
        if variant=='worn':
            # Concave torn upper edge, built from trapezoids to keep mesh triangulation explicit.
            xs=np.linspace(-length/2,length/2,9)
            top=np.array([1,.99,.83,.95,.72,.9,.8,.97,1])*height
            for i in range(8):
                self.panel(path+f'/TornWall_{i}',[(xs[i],-width/2,0),(xs[i+1],-width/2,0),
                    (xs[i+1],-width/2,top[i+1]),(xs[i],-width/2,top[i])],paper,True)
                self.box(path+f'/FrayedEdge_{i}',[(xs[i]+xs[i+1])/2,-width/2-.0006,(top[i]+top[i+1])/2],
                         [length/9,.0012,.0025],edge)
            self.box(path+'/CrushedLid',[0,.002,height-.009],[length,width*.92,t],paper,True,rotation=(9,0,-2))
            # Surface scuffs are visible physical markings, independent of the metadata label.
            for i in range(6):
                self.box(path+f'/Scuff_{i}',[-.055+i*.018,-width/2-.001,height*(.28+.035*(i%3))],
                         [.012,.0005,.003],edge,rotation=(0,10*(-1)**i,0))
        else:
            self.box(path+'/Front',[0,-(width-t)/2,height/2],[length,t,height],paper,True)
        if variant=='open':
            # Four flaps open outwards. There is no hidden closed cube filling the cavity.
            for sign in [-1,1]:
                self.box(path+f'/LongFlap_{sign:+d}'.replace('+','p').replace('-','m'),
                         [0,sign*(width/2+width*.20),height+width*.16],
                         [length,width*.52,t],paper,True,rotation=(sign*38,0,0))
                self.box(path+f'/EndFlap_{sign:+d}'.replace('+','p').replace('-','m'),
                         [sign*(length/2+width*.17),0,height+width*.18],
                         [width*.5,width,t],paper,True,rotation=(0,-sign*47,0))
        elif variant=='normal':
            self.box(path+'/Lid',[0,0,height-t/2],[length,width,t],paper,True)
            self.box(path+'/SealingTape',[0,0,height+.0003],[length,.014,.0006],tape)
            self.box(path+'/FoldSeam',[0,0,height+.0007],[length,.0006,.0002],inner)
        # Small shipping sticker and printed bars, with no good/bad class text.
        self.box(path+'/Label',[length*.15,-width/2-.001,height*.53],[.047,.0006,.039],white)
        for i in range(13):
            self.box(path+f'/Barcode_{i}',[length*.15-.019+i*.003,-width/2-.0015,height*.53],
                     [.0007+(i%3)*.0003,.0003,.023],ink)
        row={'object_id':product_id,'prim_path':path,'ground_truth':variant,'position':list(pos),
             'size_m':list(size),'mass_kg':.12 if dynamic else None,'rigid_body':dynamic}
        self.products.append(row)
        return prim
