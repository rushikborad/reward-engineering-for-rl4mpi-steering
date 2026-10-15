import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

MU0            = 4e-7 * np.pi
COIL_RADIUS    = 0.08
N_SEGMENTS     = 10
N_TURNS_SEL    = 600
N_TURNS_DRV    = 200
N_TURNS_RX     = 200
RX_RADIUS      = 0.12
I_SEL          = 300.0
DRIVE_MAX_DEF  = 240.0

CHI            = 0.9
SPHERE_R       = 0.006
VOL            = 4.0/3.0*np.pi*SPHERE_R**3
K_PHYS         = CHI*VOL/MU0
ETA            = 3.0
A_MAX          = 50.0
MASS           = 0.01

M_SAT          = 1e-6
M_K            = 25.0

TARGET_CM      = np.array([-5.0, -5.0, 5.0])
TARGET         = TARGET_CM/100.0
TARGET_THRESH  = 0.02
MAZE_LIMIT     = 0.17
SPAWN_MIN      = 0.07
SPAWN_MAX      = 0.14
MAX_STEPS_TRAIN= 300
MAX_STEPS_EVAL = 500
FFP_SMOOTH_ALPHA = 0.6

K_PROGRESS, K_ACTION, K_SMOOTH, K_VEL = 10.0, 0.02, 0.01, 0.002
BONUS_OK, BONUS_OOB = 50.0, 50.0

G_SEL     = 2.0
K_FFP     = 12.0
FFP_RANGE = 0.16


def circular_coil_B(point, center, axis, I_eff):
    axis = np.asarray(axis, float); axis = axis/np.linalg.norm(axis)
    tmp = np.array([1.0,0,0]) if abs(axis[0])<0.9 else np.array([0,1.0,0])
    u = np.cross(axis, tmp); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    th = np.linspace(0, 2*np.pi, N_SEGMENTS, endpoint=False)
    dth = 2*np.pi/N_SEGMENTS
    pts = center + COIL_RADIUS*(np.outer(np.cos(th),u)+np.outer(np.sin(th),v))
    dl = COIL_RADIUS*dth*(np.outer(-np.sin(th),u)+np.outer(np.cos(th),v))
    r = point - pts
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    rn = np.clip(rn, 1e-4, None)
    dB = np.cross(dl, r) / (rn**3)
    return (MU0*I_eff/(4*np.pi))*dB.sum(axis=0)


class MPIScanner3DEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, xml=str(__import__("pathlib").Path(__file__).resolve().parent / "easy_3d_obstacle.xml"), max_steps=MAX_STEPS_TRAIN,
                 drive_current_max=DRIVE_MAX_DEF, frame_skip=2,
                 success_thresh=TARGET_THRESH, seed=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data  = mujoco.MjData(self.model)
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.drive_max = drive_current_max
        self.success_thresh = success_thresh
        self._sx = self.model.joint("sphere_slide_x").qposadr[0]
        self.rng = np.random.default_rng(seed)

        def site(n): return self.model.site(n).id
        self.sel = [
            (site("sel_x_neg_center"), [1,0,0]), (site("sel_x_pos_center"), [1,0,0]),
            (site("sel_y_neg_center"), [0,1,0]), (site("sel_y_pos_center"), [0,1,0]),
            (site("sel_z_neg_center"), [0,0,1]), (site("sel_z_pos_center"), [0,0,1]),
        ]
        self.drv_x = [(site("drv_x_neg_center"), [1,0,0]), (site("drv_x_pos_center"), [1,0,0])]
        self.drv_y = [(site("drv_y_neg_center"), [0,1,0]), (site("drv_y_pos_center"), [0,1,0])]
        self.drv_z = [(site("drv_z_neg_center"), [0,0,1]), (site("drv_z_pos_center"), [0,0,1])]
        self.rx_center = np.array([0,0,0.05]); self.rx_axis = np.array([0,1.0,0])

        mujoco.mj_forward(self.model, self.data)
        self._coil_cache = None

        self.action_space = spaces.Box(-1.0,1.0,shape=(3,),dtype=np.float32)
        high = np.full(16, np.inf, np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.prev_dist=None; self.prev_action=np.zeros(3,np.float32)
        self.prev_flux=0.0; self.ffp=np.zeros(3); self.steps=0

    def _centers(self):
        mujoco.mj_forward(self.model, self.data)

    def _build_coil_cache(self):
        coils=[]
        eff=[]
        for sid,ax in self.sel:      coils.append((self.data.site_xpos[sid].copy(),ax)); eff.append(0)
        for sid,ax in self.drv_x:    coils.append((self.data.site_xpos[sid].copy(),ax)); eff.append(1)
        for sid,ax in self.drv_y:    coils.append((self.data.site_xpos[sid].copy(),ax)); eff.append(2)
        for sid,ax in self.drv_z:    coils.append((self.data.site_xpos[sid].copy(),ax)); eff.append(3)
        th=np.linspace(0,2*np.pi,N_SEGMENTS,endpoint=False); dth=2*np.pi/N_SEGMENTS
        P=[]; DL=[]
        for center,ax in coils:
            ax=np.asarray(ax,float); ax/=np.linalg.norm(ax)
            tmp=np.array([1.0,0,0]) if abs(ax[0])<0.9 else np.array([0,1.0,0])
            u=np.cross(ax,tmp); u/=np.linalg.norm(u); v=np.cross(ax,u)
            pts=center+COIL_RADIUS*(np.outer(np.cos(th),u)+np.outer(np.sin(th),v))
            dl=COIL_RADIUS*dth*(np.outer(-np.sin(th),u)+np.outer(np.cos(th),v))
            P.append(pts); DL.append(dl)
        self._coil_cache=(np.array(P), np.array(DL), np.array(eff))

    def _B_total(self, p, Ix, Iy, Iz):
        if self._coil_cache is None: self._build_coil_cache()
        P,DL,eff=self._coil_cache
        Ieff=np.empty(len(eff))
        Ieff[eff==0]=I_SEL*N_TURNS_SEL
        Ieff[eff==1]=Ix*N_TURNS_DRV; Ieff[eff==2]=Iy*N_TURNS_DRV; Ieff[eff==3]=Iz*N_TURNS_DRV
        r=p[None,None,:]-P
        rn=np.linalg.norm(r,axis=2,keepdims=True); rn=np.clip(rn,1e-4,None)
        dB=np.cross(DL,r)/(rn**3)
        Bc=dB.sum(axis=1)
        B=(MU0/(4*np.pi))*(Ieff[:,None]*Bc).sum(axis=0)
        return B

    def _grad_B2(self, p, Ix, Iy, Iz, h=1e-3):
        g = np.zeros(3)
        for i in range(3):
            dp = np.zeros(3); dp[i]=h
            Bp = self._B_total(p+dp, Ix,Iy,Iz); Bm = self._B_total(p-dp, Ix,Iy,Iz)
            g[i] = (Bp@Bp - Bm@Bm)/(2*h)
        return g

    def _ffp(self, Ix, Iy, Iz, iters=1):
        p = self.ffp.copy()
        for _ in range(iters):
            B = self._B_total(p, Ix,Iy,Iz)
            J = np.zeros((3,3)); h=1e-3
            for i in range(3):
                dp=np.zeros(3); dp[i]=h
                J[:,i]=(self._B_total(p+dp,Ix,Iy,Iz)-self._B_total(p-dp,Ix,Iy,Iz))/(2*h)
            try:
                A = J.T@J + 1e-6*np.eye(3)
                step = np.linalg.solve(A, -J.T@B)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            p = p + np.clip(step, -0.05, 0.05)
            p = np.clip(p, -0.17, 0.17)
        if not np.all(np.isfinite(p)):
            p = np.zeros(3)
        return p

    def _u_rx(self, p, Ix, Iy, Iz, dt):
        B = self._B_total(p, Ix,Iy,Iz); Bn=np.linalg.norm(B)
        if Bn<1e-12: m=np.zeros(3)
        else: m = M_SAT*np.tanh(M_K*Bn)*(B/Bn)
        B_rx = circular_coil_B(p, self.rx_center, self.rx_axis, N_TURNS_RX)
        flux = float(m@B_rx)
        u = -(flux-self.prev_flux)/dt
        self.prev_flux = flux
        return u

    def _spawn(self):
        v=self.rng.normal(size=3); v/=np.linalg.norm(v)
        d=self.rng.uniform(SPAWN_MIN,SPAWN_MAX)
        return np.clip(TARGET+v*d, -0.16,0.16)

    def _obs(self, u_rx, ffp_cmd):
        pos=self.data.qpos[self._sx:self._sx+3].copy()
        vel=self.data.qvel[self._sx:self._sx+3].copy()
        to_t=TARGET-pos
        return np.concatenate([pos,vel,self.ffp,to_t,[u_rx],ffp_cmd/FFP_RANGE]).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None: self.rng=np.random.default_rng(seed)
        mujoco.mj_resetData(self.model,self.data)
        sp=self._spawn()
        self.data.qpos[self._sx:self._sx+3]=sp
        self.data.qvel[self._sx:self._sx+3]=0.0
        mujoco.mj_forward(self.model,self.data)
        self.prev_dist=float(np.linalg.norm(TARGET-sp))
        self.prev_action=np.zeros(3,np.float32)
        self.prev_flux=0.0; self.ffp=np.zeros(3); self.steps=0
        self._coil_cache=None
        return self._obs(0.0, np.zeros(3)), {}

    def step(self, action):
        action=np.clip(action,-1,1).astype(np.float32)
        ffp_cmd = action * FFP_RANGE
        self.ffp = FFP_SMOOTH_ALPHA*self.ffp + (1-FFP_SMOOTH_ALPHA)*ffp_cmd
        dt=self.model.opt.timestep*self.frame_skip

        for _ in range(self.frame_skip):
            pos=self.data.qpos[self._sx:self._sx+3]
            vel=self.data.qvel[self._sx:self._sx+3]
            d = pos - self.ffp
            Fmag = -K_FFP * d
            Fdrag= -6*np.pi*ETA*SPHERE_R*vel
            F = Fmag+Fdrag
            Fclip = MASS*A_MAX
            n=np.linalg.norm(F)
            if n>Fclip: F=F*(Fclip/n)
            self.data.qfrc_applied[self._sx:self._sx+3]=F
            mujoco.mj_step(self.model,self.data)
        self.data.qfrc_applied[self._sx:self._sx+3]=0.0
        self.steps+=1

        pos=self.data.qpos[self._sx:self._sx+3]
        vel=self.data.qvel[self._sx:self._sx+3]
        dist=float(np.linalg.norm(TARGET-pos))
        u_rx=self._u_rx_ffp(pos, dt)

        progress=self.prev_dist-dist
        reward=(K_PROGRESS*progress - K_ACTION*float(action@action)
                - K_SMOOTH*float((action-self.prev_action)@(action-self.prev_action))
                - K_VEL*float(vel@vel))
        terminated=False
        success = dist<self.success_thresh
        oob = np.any(np.abs(pos)>MAZE_LIMIT)
        if success: reward+=BONUS_OK; terminated=True
        elif oob:   reward-=BONUS_OOB; terminated=True
        truncated = self.steps>=self.max_steps
        self.prev_dist=dist; self.prev_action=action
        info={"dist":dist,"success":bool(success),"oob":bool(oob)}
        return self._obs(u_rx, ffp_cmd), float(reward), terminated, truncated, info

    def _u_rx_ffp(self, p, dt):
        B = G_SEL*(p - self.ffp)
        Bn=np.linalg.norm(B)
        if Bn<1e-12: m=np.zeros(3)
        else: m = M_SAT*np.tanh(M_K*Bn)*(B/Bn)
        d_rx = self.rx_center - p; nrx=np.linalg.norm(d_rx)
        B_rx = d_rx/nrx if nrx>1e-9 else np.zeros(3)
        flux=float(m@B_rx)
        u=-(flux-self.prev_flux)/dt
        self.prev_flux=flux
        return u


def make_env(seed=0, max_steps=MAX_STEPS_TRAIN, success_thresh=TARGET_THRESH):
    def _f(): return MPIScanner3DEnv(max_steps=max_steps, success_thresh=success_thresh, seed=seed)
    return _f
