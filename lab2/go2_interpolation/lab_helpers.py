import math
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import Delaunay
from go2_sim import load_simulation, step_simulation, CAMERA_NAME
from go2_mpc import StandingMPC, snout_position

W,H = 640,360
RAMP=0.8
SETTLE=1.8
SAMPLE=0.3


def nose_pixel(model,data):
    cid=model.camera(CAMERA_NAME).id
    camera=data.cam_xmat[cid].reshape(3,3)
    point=camera.T @ (snout_position(data)-data.cam_xpos[cid])
    depth=-point[2]
    if depth<=0: raise RuntimeError('Нос находится позади камеры')
    f=H/(2*np.tan(np.deg2rad(model.cam_fovy[cid])/2))
    return np.array([W/2+f*point[0]/depth,H/2-f*point[1]/depth])


class Experiment:
    def __init__(self):
        self.model,self.data=load_simulation()
        self.controller=StandingMPC(self.model,self.data,lambda t:(0.,0.))

    def reset(self,reference):
        model,data=self.model,self.data
        mujoco.mj_resetDataKeyframe(model,data,model.key('home').id)
        mujoco.mj_forward(model,data)
        self.controller.reference=reference
        self.controller.calls=0
        self.controller.force[:]=0
        self.controller.mpc.reset_history()
        self.controller.mpc.x0=self.controller.measure(data)
        self.controller.mpc.u0=np.zeros(12)
        self.controller.mpc.set_initial_guess()
        # Версия do-mpc зафиксирована: следующий solve не использует прежние множители.
        self.controller.mpc.flags['initial_run']=False

    def step(self):
        step_simulation(self.model,self.data,self.controller)
        if not np.all(np.isfinite(self.data.qpos)) or self.data.qpos[2]<.17:
            raise RuntimeError('Робот потерял стойку: уменьшите диапазон команд')

    def measure(self,pitch,yaw):
        def reference(t):
            blend=.5-.5*np.cos(np.pi*np.clip(t/RAMP,0,1))
            return float(blend*pitch),float(blend*yaw)
        self.reset(reference)
        pixels=[];states=[]
        while self.data.time<SETTLE+SAMPLE-1e-9:
            self.step()
            if self.data.time>=SETTLE:
                pixels.append(nose_pixel(self.model,self.data))
                states.append(self.controller.measure(self.data))
        pixels=np.array(pixels);states=np.array(states)
        if np.max(np.linalg.norm(states[:,-3:],axis=1))>.025:
            raise RuntimeError('Измерение ещё не установилось: увеличьте SETTLE')
        return dict(command=np.array([pitch,yaw]),pixel=pixels.mean(axis=0),
                    scatter=pixels.std(axis=0),rpy=states[:,:3].mean(axis=0),
                    height=float(self.data.qpos[2]))


def sample_commands(experiment,commands,verbose=True):
    records=[]
    for i,(pitch,yaw) in enumerate(commands):
        records.append(experiment.measure(pitch,yaw))
        if verbose and ((i+1)%5==0 or i+1==len(commands)):
            print(f'{i+1}/{len(commands)}',flush=True)
    return {key:np.array([record[key] for record in records]) for key in records[0]}
