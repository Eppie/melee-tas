"""Retime a native Melee pose for offline shots, leaving game frames unchanged."""
import struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline
from scipy.interpolate import CubicSpline, PchipInterpolator

class Skeleton:
    def __init__(self, path, start=48, end=87):
        x=np.loadtxt(path)
        self.clock=np.arange(start,end+1)
        self.poses=[]
        for player in range(2):
            d=x[(x[:,1]==player)&(x[:,0]>=start)&(x[:,0]<=end)]
            n=int(d[:,2].max())+1
            mat=d[:len(self.clock)*n].reshape(len(self.clock), n, -1)
            assert (mat[:,:,0]==self.clock[:,None]).all()
            assert (mat[:,:,2]==np.arange(n)).all()
            parents=mat[0,:,3].astype(int)
            assert np.all(mat[:,:,3]==parents)
            assert np.all(parents<np.arange(n))
            m=np.zeros((len(self.clock),n,4,4))
            m[:,:,:3]=mat[:,:,6:].reshape(len(self.clock),n,3,4)
            m[:,:,3,3]=1
            self.poses.append((parents,m))
    def sample(self, t):
        t=np.asarray(t,dtype=float).reshape(-1)
        if np.min(t)<self.clock[0] or np.max(t)>self.clock[-1]:
            raise ValueError('Insufficient native frames')
        players=[]
        for tree,world in self.poses:
            # Decompose the joint-to-parent transforms. Third-axis stretch
            # may reverse sign as the tongue folds inside Yoshi's mouth.
            local=world.copy()
            local[:,1:]=np.linalg.solve(world[:,tree[1:]],world[:,1:])
            loc=local[:,:,:3,:3]
            sign=np.sign(np.linalg.det(loc))
            adjusted=loc.copy()
            adjusted[:,:,:,2]*=sign[:,:,None]
            u,s,v=np.linalg.svd(adjusted)
            rot=u@v
            # Preserve the exact length/scale and any shear needed by skinning.
            stretch=rot.swapaxes(2,3)@loc
            size=PchipInterpolator(self.clock,stretch)(t)
            trans=CubicSpline(self.clock,local[:,:,:3,3])(t)
            m=np.zeros((len(t),len(tree),4,4))
            m[:,:,3,3]=1
            for j,parent in enumerate(tree):
                r=RotationSpline(self.clock, Rotation.from_matrix(rot[:,j]))(t).as_matrix()
                m[:,j,:3,:3]=r@size[:,j]
                m[:,j,:3,3]=trans[:,j]
                if parent>=0:m[:,j]=m[:,parent]@m[:,j]
            # Keep measured frames bit-exact, even for matrix elements near zero.
            exact=(np.abs(t-np.rint(t))<1e-9)
            np.testing.assert_allclose(m[exact],world[np.rint(t[exact]).astype(int)-self.clock[0]],atol=.00005)
            m[exact]=world[np.rint(t[exact]).astype(int)-self.clock[0]]
            players.append(m[:,:,:3,:])
        return np.concatenate(players,axis=1).astype('<f4')

def write(path, times, frames):
    with open(path,'wb') as dest:
        for i,mat in zip(times,frames,strict=True):
            dest.write(struct.pack('<ii',int(i),len(mat)))
            dest.write(mat.astype('<f4',copy=False).tobytes())

if __name__=='__main__':
    s=Skeleton('volcano.bones')
    print([len(p) for p,_ in s.poses])
    t=np.arange(60,69.25,.25)
    pose=s.sample(t)
    write('interp.dat',range(43,43+len(t)),pose)
    print(pose.shape)
    print(np.c_[t,pose[:,68,:,3].round(3)][::4])
