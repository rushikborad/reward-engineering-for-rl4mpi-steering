"""
mpi3d_book_env.py — 3D MPI steering using the LINEAR near-FFP physics from
Knopp & Buzug (Introduction into MPI), which makes the task faithful, fast,
AND controllable (the fix for the earlier full-Biot-Savart failures).

Physics (book Sec. 2.4, Eq. 2.52):
  * Near the field-free point the selection field is LINEAR:
        H_sel(r) = G ⊙ (r − r_ffp)
    with the Maxwell-forced asymmetric gradients  Gy = −2 Gx = −2 Gz.
  * The DRIVE field shifts the FFP linearly:  r_ffp = (drive field)/G.
    So commanding currents moves the FFP by an invertible linear map — no
    expensive solver, no instability (this is what broke the earlier envs).
  * FOCUS field adds a slow, strong bias to r_ffp, extending reach
    (book Sec. 2.6) — still linear, so it does not enlarge the control burden.
  * Force on the particle:  F = ½ (χ V / µ0) ∇|B|²  ≈  −k (r − r_ffp)
    a restoring pull toward the FFP (analytic; cheap), plus Stokes drag.

Action (3-D): commanded FFP position, normalised to the reachable range.
Observation (16-D): pos(3) vel(3) ffp(3) to_target(3) dist(1) u_rx(1) + pad(2? no)
  -> we use: pos3 vel3 ffp3 rel3 dist1 u_rx1 = 14, +ffp_cmd would be redundant.
Reward: potential-based shaping (PBRS), success at SUCCESS_THRESH.
"""
import numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces

# ---- gradients calibrated to Knopp & Buzug real values ----
# Book: |Gy| = 3 T/m (strong axis), Gy = -2 Gx = -2 Gz  =>  Gx=Gz=1.5 T/m.
GX =  1.5            # T/m
GY = -3.0            # T/m (strong axis, book's 3 T/m)
GZ =  1.5            # T/m
GRAD = np.array([GX,GY,GZ])
MU0  = 4e-7*np.pi

# Reachability from real field strengths:  FFP shift = field / gradient.
# Drive field capped at 20 mT (SAR/PNS limit) -> ~13 mm on x/z, ~6.7 mm on y.
DRIVE_FIELD = 20e-3   # 20 mT drive amplitude (book's SAR/PNS-limited value)
FOCUS_FIELD = 100e-3  # 100 mT focus amplitude (extends FOV; strong slow field)
# reachable FFP travel per axis (use strong-axis gradient as the conservative bound)
DRIVE_REACH = DRIVE_FIELD/np.min(np.abs(GRAD))   # ~13 mm (x/z), book value
FOCUS_REACH = FOCUS_FIELD/np.min(np.abs(GRAD))   # ~67 mm with focus
REACH_MAX   = FOCUS_REACH
FIELD_CENTER = np.array([0.0,0.0,0.10])   # workspace/coil centre (matches XML)

# force / dynamics
K_PULL   = 12.0      # effective restoring stiffness toward the FFP (N/m)
ETA      = 3.0       # Stokes drag coefficient scale
SPHERE_R = 0.02
MASS     = 0.01
A_MAX    = 60.0
FFP_SMOOTH = 0.3     # command smoothing (drive slew limit analogue)

# task
TARGET_DEFAULT = (0.02,0.02,0.10)
SUCCESS_THRESH = 0.005
PREC_THRESH    = 0.002
WORKSPACE      = 0.10          # boundary radius from FIELD_CENTER (contains reach)
SPAWN_MIN      = 0.01
SPAWN_MAX      = 0.06
MAX_STEPS_DEFAULT = 400

# PBRS reward
K_PROG=20.0; GAMMA=0.99; K_CTRL=0.01; K_VEL=0.05; VEL_GATE=0.015
K_SUCC=50.0; K_HOLD=1.0


class MPI3DBookEnv(gym.Env):
    metadata={"render_modes":["rgb_array","none"]}

    def __init__(self, xml=str(__import__("pathlib").Path(__file__).resolve().parent / "easy_3d_fixed.xml"), max_steps=MAX_STEPS_DEFAULT,
                 target=TARGET_DEFAULT, success_thresh=SUCCESS_THRESH,
                 spawn_max=SPAWN_MAX, seed=None):
        super().__init__()
        self.model=mujoco.MjModel.from_xml_path(xml)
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

    # ---- book physics: linear selection field near the FFP ----
    def _B_total(self, pos):
        # H_sel = G ⊙ (pos - ffp);  |B| ~ |G ⊙ (pos-ffp)|
        return GRAD*(pos-self.ffp)

    def _grad_B2(self, pos):
        # ∇|B|² for B = G⊙(pos-ffp):  d/dr_i |B|² = 2 G_i² (pos_i - ffp_i)
        d=pos-self.ffp
        return 2.0*(GRAD**2)*d

    def _u_rx(self, pos):
        # MPI receive signal proxy: strong when particle is near the FFP
        d=np.linalg.norm(pos-self.ffp)
        return float(np.exp(-(d/0.02)**2))

    def _pos(self):
        mujoco.mj_forward(self.model,self.data)
        return self.data.xpos[self._sphere_bid].copy()   # true world position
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
            sp=self._target+v*d  # spawn on shell around target (clamped to reach below)
            if np.linalg.norm(sp-self._target)>=SPAWN_MIN: break
        self.data.qpos[[self.qx,self.qy,self.qz]]=sp; self.data.qvel[:]=0
        tid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"target")
        if self.model.body_mocapid[tid]>=0:
            self.data.mocap_pos[self.model.body_mocapid[tid]]=self._target
        else:
            self.model.body_pos[tid]=self._target
        self.ffp=sp.copy(); self.u_rx=0.0; self.steps=0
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
        ffp_cmd=FIELD_CENTER+action*REACH_MAX        # commanded FFP about the field centre
        # hard-clip to the physical reachable sphere (book: field/gradient limit)
        off=ffp_cmd-FIELD_CENTER; r=np.linalg.norm(off)
        if r>REACH_MAX: ffp_cmd=FIELD_CENTER+off*(REACH_MAX/r)
        self.ffp=FFP_SMOOTH*self.ffp+(1-FFP_SMOOTH)*ffp_cmd
        # also clamp the smoothed FFP so it can never drift past the limit
        off2=self.ffp-FIELD_CENTER; r2=np.linalg.norm(off2)
        if r2>REACH_MAX: self.ffp=FIELD_CENTER+off2*(REACH_MAX/r2)
        # move FFP marker
        self.data.qpos[[self.fx,self.fy,self.fz]]=self.ffp
        for _ in range(self.frame_skip):
            pos=self._pos(); vel=self._vel()
            gB2=self._grad_B2(pos)
            Kphys=K_PULL/(2.0*np.mean(GRAD**2))       # scale grad|B|² to a stiffness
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
        terminated=bool(success or oob); truncated=self.steps>=self.max_steps
        self.prev_dist=dist; self.prev_action=action
        info={"dist":dist,"success":bool(success),"oob":bool(oob),"precision":bool(dist<PREC_THRESH)}
        return self._obs(),float(reward),terminated,truncated,info


def make_env(seed=0,**kw):
    def _f(): return MPI3DBookEnv(seed=seed,**kw)
    return _f


if __name__=="__main__":
    env=MPI3DBookEnv()
    obs,_=env.reset()
    print("obs",obs.shape,"action",env.action_space.shape)
    # reach test: command FFP toward far target, does robot follow?
    import numpy as np
    for tgt in [(0.05,0.05,0.10),(0.10,0.08,0.12),(0.12,0.10,0.12)]:
        env.set_target(tgt); env.set_spawn_max(0.05)
        succ=0
        for ep in range(4):
            obs,_=env.reset(); md=9
            for i in range(300):
                pos=env._pos(); vel=env._vel()
                cmd=np.clip(np.array(tgt)/REACH_MAX,-1,1).astype(np.float32)
                obs,r,t1,t2,info=env.step(cmd); md=min(md,info["dist"])
                if t1 or t2: break
            succ+=md<0.02
        dc=np.linalg.norm(np.array(tgt))*100
        print("target %.0fcm: %d/4 (closest last %.1fcm)"%(dc,succ,md*100))