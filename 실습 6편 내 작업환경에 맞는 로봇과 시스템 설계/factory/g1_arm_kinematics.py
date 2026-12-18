"""USD-joint-frame forward kinematics and bounded numerical IK for G1 arms."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pxr import UsdPhysics


def transform(pos,quat):
    T=np.eye(4);T[:3,3]=pos
    T[:3,:3]=Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]).as_matrix()
    return T


class G1ArmKinematics:
    def __init__(self,stage,robot,emit):
        self.robot=robot;self.view=robot._articulation_view;self.chains=[];self.indices=[];self.parents=[]
        joints={}
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith('/World/FactoryG1') or not prim.IsA(UsdPhysics.Joint):continue
            joint=UsdPhysics.Joint(prim);child=joint.GetBody1Rel().GetTargets();parent=joint.GetBody0Rel().GetTargets()
            if child and parent:joints[child[0].name]=(prim,joint,parent[0].name)
        for side in ['left','right']:
            name=side+'_hand_palm_link';chain=[]
            while name!='torso_link':
                prim,joint,parent=joints[name];dof=robot.dof_names.index(prim.GetName()) if prim.GetName() in robot.dof_names else None
                axis=np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())] if dof is not None else None
                chain.append((dof,transform(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                              np.linalg.inv(transform(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),axis))
                name=parent
            chain.reverse();self.chains.append(chain);self.indices.append(np.array([x[0] for x in chain if x[0] is not None]))
        self.torso=self.view.get_body_index('torso_link')
        self.palms=[self.view.get_body_index(side+'_hand_palm_link') for side in ['left','right']]
        self.bounds=self.view.get_dof_limits()[0];q=robot.get_joint_positions()
        links=self.view._physics_view.get_link_transforms()[0]
        errors=[float(np.linalg.norm(self.forward(k,q[self.indices[k]])[:3,3]-links[self.palms[k],:3])) for k in range(2)]
        emit('g1_arm_fk_validation',position_errors_m=errors,joint_limits=self.bounds.tolist(),chains=[[robot.dof_names[i] for i in idx] for idx in self.indices])
        if max(errors)>.02:raise RuntimeError('USD arm forward kinematics disagrees with physical links')
        self.last=[q[idx].copy() for idx in self.indices]

    def forward(self,k,angles,base=None):
        if base is None:
            state=self.view._physics_view.get_link_transforms()[0,self.torso]
            base=np.eye(4);base[:3,:3]=Rotation.from_quat(state[3:]).as_matrix();base[:3,3]=state[:3]
        T=base.copy();j=0
        for dof,parent,child,axis in self.chains[k]:
            R=np.eye(4)
            if dof is not None:R[:3,:3]=Rotation.from_rotvec(axis*angles[j]).as_matrix();j+=1
            T=T@parent@R@child
        return T

    def forward_jacobian(self,k,angles,base):
        T=base.copy();origins=[];axes=[];j=0
        for dof,parent,child,axis in self.chains[k]:
            T=T@parent
            if dof is not None:
                origins.append(T[:3,3].copy());axes.append(T[:3,:3]@axis)
                R=np.eye(4);R[:3,:3]=Rotation.from_rotvec(axis*angles[j]).as_matrix();j+=1
                T=T@R
            T=T@child
        axes=np.asarray(axes).T
        J=np.cross(axes.T,T[:3,3]-np.asarray(origins)).T
        return T,J,axes

    def solve(self,k,position,rotation,orientation_weight=.1):
        state=self.view._physics_view.get_link_transforms()[0,self.torso]
        base=np.eye(4);base[:3,:3]=Rotation.from_quat(state[3:]).as_matrix();base[:3,3]=state[:3]
        prior=self.last[k].copy()
        target_rotation=rotation.as_matrix();cached_q=None;cached=None
        def evaluate(q):
            nonlocal cached_q,cached
            if cached_q is not None and np.array_equal(q,cached_q):return cached
            T,J,axes=self.forward_jacobian(k,q,base)
            phi=Rotation.from_matrix(target_rotation.T@T[:3,:3]).as_rotvec()
            x,y,z=phi;hat=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            angle=np.linalg.norm(phi)
            coefficient=1/12 if angle<1e-4 else (1-.5*angle/np.tan(.5*angle))/(angle*angle)
            inverse_left=np.eye(3)-.5*hat+coefficient*(hat@hat)
            residual=np.r_[T[:3,3]-position,orientation_weight*phi,.002*(q-prior)]
            jacobian=np.vstack([J,orientation_weight*inverse_left@target_rotation.T@axes,.002*np.eye(7)])
            cached_q=q.copy();cached=(residual,jacobian)
            return cached
        def residual(q):return evaluate(q)[0]
        def jacobian(q):return evaluate(q)[1]
        if not getattr(self,'jacobian_validated',False):
            numeric=np.column_stack([(residual(prior+np.eye(7)[i]*1e-6)-residual(prior-np.eye(7)[i]*1e-6))/2e-6 for i in range(7)])
            error=float(np.max(np.abs(numeric-jacobian(prior))))
            if error>1e-4:raise RuntimeError(f'Analytic IK Jacobian mismatch: {error}')
            self.jacobian_validated=True
        bounds=self.bounds[self.indices[k]]
        answer=least_squares(residual,np.clip(prior,bounds[:,0]+.001,bounds[:,1]-.001),
                             jac=jacobian,bounds=(bounds[:,0]+.001,bounds[:,1]-.001),max_nfev=30,ftol=1e-5,xtol=1e-5,gtol=1e-5)
        if np.linalg.norm(residual(answer.x)[:3])>.02:
            # The symmetric arm supplies a useful alternative elbow branch.
            seed=self.last[1-k]*np.array([1,-1,-1,1,-1,1,-1])
            other=least_squares(residual,np.clip(seed,bounds[:,0]+.001,bounds[:,1]-.001),
                                jac=jacobian,bounds=(bounds[:,0]+.001,bounds[:,1]-.001),max_nfev=60,ftol=1e-5,xtol=1e-5,gtol=1e-5)
            if np.linalg.norm(residual(other.x))<np.linalg.norm(residual(answer.x)):answer=other
        if np.linalg.norm(residual(answer.x)[:3])>.02:
            # A learned upper-body trial can leave a different wrist/elbow branch.
            # Try the neutral branch as well; this changes targets, never joint poses.
            seed=np.zeros(7);seed[3]=.5
            other=least_squares(residual,np.clip(seed,bounds[:,0]+.001,bounds[:,1]-.001),
                                jac=jacobian,bounds=(bounds[:,0]+.001,bounds[:,1]-.001),max_nfev=60,ftol=1e-5,xtol=1e-5,gtol=1e-5)
            if np.linalg.norm(residual(other.x))<np.linalg.norm(residual(answer.x)):answer=other
        self.last[k]=answer.x
        return answer.x,float(np.linalg.norm(residual(answer.x)[:3]))
