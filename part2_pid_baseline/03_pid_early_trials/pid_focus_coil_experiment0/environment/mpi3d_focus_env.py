from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

GX =  1.5
GY = -3.0
GZ =  1.5
GRAD = np.array([GX,GY,GZ])
MU0  = 4e-7*np.pi

DRIVE_FIELD = 20e-3
FOCUS_FIELD = 100e-3
DRIVE_REACH_AXIS = DRIVE_FIELD / np.abs(GRAD)
FOCUS_REACH_AXIS = FOCUS_FIELD / np.abs(GRAD)
REACH_MAX = FOCUS_REACH_AXIS
FIELD_CENTER = np.array([0.0,0.0,0.10])
DEFAULT_XML = Path(__file__).resolve().with_name("easy_3d_focus_coils.xml")

K_PULL   = 12.0
ETA      = 3.0
SPHERE_R = 0.02
MASS     = 0.01
A_MAX    = 60.0
FFP_SMOOTH = 0.3

TARGET_DEFAULT = (0.02,0.02,0.10)
SUCCESS_THRESH = 0.005
PREC_THRESH    = 0.01
WORKSPACE      = 0.10
SPAWN_MIN      = 0.01
SPAWN_MAX      = 0.06
MAX_STEPS_DEFAULT = 400

K_PROG=20.0; GAMMA=0.99; K_CTRL=0.01; K_VEL=0.05; VEL_GATE=0.015
K_SUCC=50.0; K_HOLD=1.0


class MPI3DBookEnv(gym.Env):
    metadata={"render_modes":["rgb_array","none"]}

    def __init__(self, xml=None, max_steps=MAX_STEPS_DEFAULT,
                 target=TARGET_DEFAULT, success_thresh=SUCCESS_THRESH,
                 spawn_max=SPAWN_MAX, seed=None):
        super().__init__()
        xml_path = Path(xml).expanduser().resolve() if xml else DEFAULT_XML
        if not xml_path.exists():
            raise FileNotFoundError(f"MuJoCo XML not found: {xml_path}")
        self.xml_path = xml_path
        self.model=mujoco.MjModel.from_xml_path(str(xml_path))
        self.data=mujoco.MjData(self.model)
        self.max_steps=int(max_steps); self.success_thresh=float(success_thresh)
        self.spawn_min=float(SPAWN_MIN); self.spawn_max=float(spawn_max); self.rng=np.random.default_rng(seed)
        self._target=np.array(target,float)
        self.frame_skip=2

        j=lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n)]
        self.qx,self.qy,self.qz=j("sphere_slide_x"),j("sphere_slide_y"),j("sphere_slide_z")
        self._sphere_bid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"sphere")
        self.fx,self.fy,self.fz=j("ffp_slide_x"),j("ffp_slide_y"),j("ffp_slide_z")
        self._sadr=self.qx

        self.action_space=spaces.Box(-1,1,shape=(3,),dtype=np.float32)
        high=np.full(14,np.inf,np.float32)
        self.observation_space=spaces.Box(-high,high,dtype=np.float32)
        self.ffp=np.zeros(3); self.u_rx=0.0; self.steps=0

    def _clip_ffp(self, position):
        offset = np.asarray(position, dtype=float) - FIELD_CENTER
        return FIELD_CENTER + np.clip(offset, -FOCUS_REACH_AXIS, FOCUS_REACH_AXIS)

    def _B_total(self, pos):
        return GRAD*(pos-self.ffp)

    def _grad_B2(self, pos):
        d=pos-self.ffp
        return 2.0*(GRAD**2)*d

    def _u_rx(self, pos):
        d=np.linalg.norm(pos-self.ffp)
        return float(np.exp(-(d/0.02)**2))

    def _pos(self):
        mujoco.mj_forward(self.model,self.data)
        return self.data.xpos[self._sphere_bid].copy()
    def _vel(self): return self.data.qvel[[self.qx,self.qy,self.qz]].copy()

    def _obs(self):
        pos=self._pos(); vel=self._vel(); to_t=self._target-pos
        return np.concatenate([pos,vel,self.ffp,to_t,[np.linalg.norm(to_t)],[self.u_rx]]).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        if seed is not None: self.rng=np.random.default_rng(seed)
        mujoco.mj_resetData(self.model,self.data)
        for _ in range(100):
            v=self.rng.normal(size=3); v/=np.linalg.norm(v)
            d=self.rng.uniform(self.spawn_min,self.spawn_max)
            sp=self._target+v*d
            if np.linalg.norm(sp-self._target)>=SPAWN_MIN: break
        self.data.qpos[[self.qx,self.qy,self.qz]]=sp; self.data.qvel[:]=0
        tid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"target")
        if self.model.body_mocapid[tid]>=0:
            self.data.mocap_pos[self.model.body_mocapid[tid]]=self._target
        else:
            self.model.body_pos[tid]=self._target
        self.ffp=self._clip_ffp(sp); self.u_rx=0.0; self.steps=0
        self.data.qpos[[self.fx,self.fy,self.fz]]=self.ffp
        mujoco.mj_forward(self.model,self.data)
        self.prev_dist=float(np.linalg.norm(self._target-sp)); self.prev_action=np.zeros(3)
        return self._obs(),{}

    def set_spawn_max(self,v): self.spawn_max=float(np.clip(v,SPAWN_MIN,SPAWN_MAX))
    def set_spawn_range(self,minimum,maximum):
        self.spawn_min=float(np.clip(minimum,SPAWN_MIN,maximum))
        self.spawn_max=float(np.clip(maximum,self.spawn_min,WORKSPACE))
    def set_target(self,t): self._target=np.array(t,float)

    def step(self, action):
        action=np.clip(action,-1,1).astype(np.float32)
        ffp_cmd=FIELD_CENTER+action*FOCUS_REACH_AXIS
        self.ffp=FFP_SMOOTH*self.ffp+(1-FFP_SMOOTH)*ffp_cmd
        self.ffp=self._clip_ffp(self.ffp)
        self.data.qpos[[self.fx,self.fy,self.fz]]=self.ffp
        for _ in range(self.frame_skip):
            pos=self._pos(); vel=self._vel()
            gB2=self._grad_B2(pos)
            Kphys=K_PULL/(2.0*np.mean(GRAD**2))
            F=-0.5*Kphys*gB2 - 6*np.pi*ETA*SPHERE_R*vel
            n=np.linalg.norm(F); Fcap=MASS*A_MAX
            if n>Fcap: F=F*(Fcap/n)
            self.data.qfrc_applied[[self.qx,self.qy,self.qz]]=F
            mujoco.mj_step(self.model,self.data)
        self.data.qfrc_applied[:]=0; self.steps+=1

        pos=self._pos(); vel=self._vel()
        dist=float(np.linalg.norm(self._target-pos)); self.u_rx=self._u_rx(pos)
        progress=self.prev_dist-GAMMA*dist
        reward=(K_PROG*progress - K_CTRL*float(action@action)
                - (K_VEL*float(vel@vel) if dist<VEL_GATE else 0.0))
        success=dist<self.success_thresh; oob=np.linalg.norm(pos-FIELD_CENTER)>WORKSPACE
        if success: reward+=K_SUCC+K_HOLD
        if oob: reward-=50.0
        terminated=bool(success or oob)
        truncated=bool(not terminated and self.steps>=self.max_steps)
        self.prev_dist=dist; self.prev_action=action
        focus_field=-GRAD*(self.ffp-FIELD_CENTER)
        info={"dist":dist,"success":bool(success),"oob":bool(oob),
              "precision":bool(dist<PREC_THRESH),"ffp":self.ffp.copy(),
              "focus_field_t":focus_field.copy()}
        return self._obs(),float(reward),terminated,truncated,info

    def close(self):
        pass


def make_env(seed=0,**kw):
    def _f(): return MPI3DBookEnv(seed=seed,**kw)
    return _f


if __name__=="__main__":
    env=MPI3DBookEnv()
    obs,_=env.reset()
    print("obs",obs.shape,"action",env.action_space.shape)
    import numpy as np
    for tgt in [(0.05,0.05,0.10),(0.10,0.08,0.12),(0.12,0.10,0.12)]:
        env.set_target(tgt); env.set_spawn_max(0.05)
        succ=0
        for ep in range(4):
            obs,_=env.reset(); md=9
            for i in range(300):
                pos=env._pos(); vel=env._vel()
                cmd=np.clip((np.array(tgt)-FIELD_CENTER)/FOCUS_REACH_AXIS,-1,1).astype(np.float32)
                obs,r,t1,t2,info=env.step(cmd); md=min(md,info["dist"])
                if t1 or t2: break
            succ+=md<0.02
        dc=np.linalg.norm(np.array(tgt))*100
        print("target %.0fcm: %d/4 (closest last %.1fcm)"%(dc,succ,md*100))
