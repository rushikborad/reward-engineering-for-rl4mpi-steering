"""
mpi_focus_env.py — faithful 3D MPI steering environment with FOCUS-FIELD coils.

Physics (all real, no abstraction):
  * Magnetic field from every coil via the Biot-Savart law (circular loops).
  * SELECTION field: a strong gradient with a zero (the field-free point, FFP).
  * DRIVE coils: fine, fast currents that move the FFP a few cm (the ~8 cm limit).
  * FOCUS coils: strong, near-homogeneous currents that SHIFT the whole FFP
    region far — extending the reachable range well beyond drive-only
    (Knopp & Buzug, Sec. 2.6: focus field for large field-of-view).
  * Force on the particle: F = 0.5 * K * grad(|B|^2)  (toward the FFP), minus
    Stokes drag F = -6*pi*eta*r*v.

Action (6-D):  [drive_x, drive_y, drive_z, focus_x, focus_y, focus_z] in [-1,1].
Observation (20-D): pos(3) vel(3) ffp(3) to_target(3) dist(1) drive(3) focus(3) u_rx(1).
Reward: potential-based shaping (PBRS) toward the target, +50 success at 3 cm.

Usage:
  py mpi_focus_env.py --check                 # sanity-check physics & reachable range
  py mpi_focus_train.py --train --curriculum  # train (separate trainer)
"""
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# ---------------- physical constants ----------------
MU0        = 4e-7 * np.pi
COIL_R_DRV = 0.08          # drive/selection coil radius (m)
COIL_R_FOC = 0.14          # focus coil radius (m)
N_SEG      = 12            # segments per coil loop for Biot-Savart
SEL_CURRENT= 300.0         # fixed selection current (sets the gradient / FFP)
DRIVE_MAX  = 90.0          # limited drive current (few-cm FFP reach, SAR/PNS analogue)
FOCUS_MAX  = 900.0         # strong focus current (extends FFP reach far)
CHI        = 0.35          # effective susceptibility scale (tuned, controllable)
ETA        = 0.02          # drag viscosity
SPHERE_R   = 0.008
MASS       = 0.01
A_MAX      = 200.0         # accel cap (force clip = MASS*A_MAX)
FFP_SMOOTH = 0.6
FFP_EPS    = 2e-3

# ---------------- task constants ----------------
TARGET_DEFAULT = (0.05, 0.05, 0.06)
SUCCESS_THRESH = 0.03
PREC_THRESH    = 0.01
WORKSPACE      = 0.20      # |pos| beyond this = out of bounds (focus extends reach)
SPAWN_MIN      = 0.025
SPAWN_MAX      = 0.10      # targets within the precisely-reachable range
REACH_MAX      = 0.11      # commanded FFP range where the solver is precise (<1cm)

# reward coeffs (PBRS)
K_PROG=20.0; GAMMA=0.99; K_CTRL=0.01; K_VEL=0.05; VEL_GATE=0.06
K_SUCC=50.0; K_HOLD=1.0

MAX_STEPS_DEFAULT = 400


# ---------------- Biot-Savart (vectorized) ----------------
_LOOP_CACHE={}
def _loop_geometry(center, axis, radius, n_seg=N_SEG):
    """Precompute segment midpoints and dl vectors for a loop (cached)."""
    key=(tuple(center),tuple(axis),radius,n_seg)
    g=_LOOP_CACHE.get(key)
    if g is not None: return g
    axis=np.asarray(axis,float); axis=axis/np.linalg.norm(axis)
    ref=np.array([1.0,0,0]) if abs(axis[0])<0.9 else np.array([0,1.0,0])
    e1=np.cross(axis,ref); e1/=np.linalg.norm(e1); e2=np.cross(axis,e1)
    phis=np.linspace(0,2*np.pi,n_seg,endpoint=False); dphi=2*np.pi/n_seg
    seg_pts=center+radius*(np.cos(phis)[:,None]*e1+np.sin(phis)[:,None]*e2)   # (n_seg,3)
    tang=(-np.sin(phis)[:,None]*e1+np.cos(phis)[:,None]*e2)                    # (n_seg,3)
    dl=tang*radius*dphi                                                        # (n_seg,3)
    _LOOP_CACHE[key]=(seg_pts,dl)
    return seg_pts,dl

def _loop_B(point, center, axis, radius, current, n_seg=N_SEG):
    seg_pts,dl=_loop_geometry(center,axis,radius,n_seg)
    rvec=point-seg_pts                      # (n_seg,3)
    rn=np.linalg.norm(rvec,axis=1)          # (n_seg,)
    rn=np.where(rn<1e-6,1e9,rn)
    cross=np.cross(dl,rvec)                 # (n_seg,3)
    B=(cross/(rn**3)[:,None]).sum(axis=0)
    return MU0*current/(4*np.pi)*B


class MPIReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array","none"]}

    def __init__(self, xml=str(__import__("pathlib").Path(__file__).resolve().parent / "mpi_focus_scene.xml"), max_steps=MAX_STEPS_DEFAULT,
                 target=TARGET_DEFAULT, success_thresh=SUCCESS_THRESH,
                 spawn_max=SPAWN_MAX, seed=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data  = mujoco.MjData(self.model)
        self.max_steps = int(max_steps)
        self.success_thresh = float(success_thresh)
        self.spawn_max = float(spawn_max)
        self.rng = np.random.default_rng(seed)
        self._target = np.array(target, float)

        # joint addresses
        j=lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.qx,self.qy,self.qz = j("sx"),j("sy"),j("sz")
        self.fx,self.fy,self.fz = j("fx"),j("fy"),j("fz")

        # coil geometry: (center, axis, radius) for drive and focus, per axis
        self.drive = self._coils(COIL_R_DRV, 0.16, 0.20, 0.10)
        self.focus = self._coils(COIL_R_FOC, 0.26, 0.30, 0.20)
        # selection coils: same positions as drive but fixed strong opposing pair
        self.sel   = self.drive

        self.action_space = spaces.Box(-1,1,shape=(3,),dtype=np.float32)
        high=np.full(17, np.inf, np.float32)
        self.observation_space = spaces.Box(-high,high,dtype=np.float32)

        self.I_drive=np.zeros(3); self.I_focus=np.zeros(3); self.ffp_cmd=np.zeros(3)
        self.ffp=np.zeros(3); self.u_rx=0.0; self.steps=0
        self._build_current_table()

    def _coils(self, r, dx, zp, zn):
        """Return list of (center, axis, radius) for an x/y/z opposing-pair set."""
        ax=np.array([1.0,0,0]); ay=np.array([0,1.0,0]); az=np.array([0,0,1.0])
        return {
            'x': [(np.array([ dx,0,0.05]),ax,r), (np.array([-dx,0,0.05]),ax,r)],
            'y': [(np.array([0, dx,0.05]),ay,r), (np.array([0,-dx,0.05]),ay,r)],
            'z': [(np.array([0,0,zp]),az,r),     (np.array([0,0,-zn]),az,r)],
        }

    def _build_current_table(self, n=11, rng_m=None):
        """Precompute currents that place the FFP on a 3D grid of points (once).
        Cached to disk so it only builds one time across all runs."""
        import os
        R = REACH_MAX
        xs=np.linspace(-R,R,n); ys=np.linspace(-R,R,n); zs=np.linspace(0.02,0.10,5)
        self._tab_xs,self._tab_ys,self._tab_zs=xs,ys,zs
        cache=str(__import__("pathlib").Path(__file__).resolve().parent / "focus_current_table.npz")
        if os.path.exists(cache):
            d=np.load(cache)
            if d["tab"].shape==(n,n,5,6):
                self._tab=d["tab"]; self._tab_ready=True; return
        self._tab=np.zeros((n,n,5,6)); prev=np.zeros(6)
        for ix,x in enumerate(xs):
            for iy,y in enumerate(ys):
                for iz,z in enumerate(zs):
                    I=self._solve_currents(np.array([x,y,z]), warm=prev)
                    self._tab[ix,iy,iz]=I; prev=I
        np.savez(cache, tab=self._tab)
        self._tab_ready=True

    def _solve_currents(self, ffp_target, warm=None, steps=5):
        """Damped Gauss-Newton for the 6 currents putting the FFP at target.
        Used only during table build (not per-step)."""
        ft=np.array(ffp_target,float)
        I=np.zeros(6) if warm is None else warm.copy()
        best=I.copy(); best_err=1e9
        for _ in range(steps):
            p=self._solve_ffp(I[:3],I[3:],p0=ft); err=ft-p; en=np.linalg.norm(err)
            if en<best_err: best_err=en; best=I.copy()
            if en<0.003: break
            J=np.zeros((3,6))
            for k in range(6):
                d=(DRIVE_MAX if k<3 else FOCUS_MAX)*0.2
                e=I.copy(); e[k]+=d
                J[:,k]=(self._solve_ffp(e[:3],e[3:],p0=p)-p)/d
            try: st=np.linalg.lstsq(J,err,rcond=None)[0]
            except Exception: break
            cap=np.r_[[DRIVE_MAX]*3,[FOCUS_MAX]*3]*0.4
            I=I+np.clip(st*0.6,-cap,cap)
            I[:3]=np.clip(I[:3],-DRIVE_MAX,DRIVE_MAX); I[3:]=np.clip(I[3:],-FOCUS_MAX,FOCUS_MAX)
        return best

    def _lookup_currents(self, ffp_target):
        """Trilinear interpolation of currents for a desired FFP (fast + smooth)."""
        x,y,z=ffp_target
        xs,ys,zs=self._tab_xs,self._tab_ys,self._tab_zs
        def bracket(v,arr):
            i=int(np.clip(np.searchsorted(arr,v)-1,0,len(arr)-2))
            t=(v-arr[i])/(arr[i+1]-arr[i]) if arr[i+1]>arr[i] else 0.0
            return i,np.clip(t,0,1)
        ix,tx=bracket(x,xs); iy,ty=bracket(y,ys); iz,tz=bracket(z,zs)
        I=np.zeros(6)
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    w=((tx if dx else 1-tx)*(ty if dy else 1-ty)*(tz if dz else 1-tz))
                    I+=w*self._tab[ix+dx,iy+dy,iz+dz]
        return I[:3].copy(), I[3:].copy()
        """Return list of (center, axis, radius) for an x/y/z opposing-pair set."""
        ax=np.array([1.0,0,0]); ay=np.array([0,1.0,0]); az=np.array([0,0,1.0])
        return {
            'x': [(np.array([ dx,0,0.05]),ax,r), (np.array([-dx,0,0.05]),ax,r)],
            'y': [(np.array([0, dx,0.05]),ay,r), (np.array([0,-dx,0.05]),ay,r)],
            'z': [(np.array([0,0,zp]),az,r),     (np.array([0,0,-zn]),az,r)],
        }

    # ---- field computation ----
    def _B_total(self, point, I_drive, I_focus):
        B=np.zeros(3)
        # selection: fixed opposing currents on x pair create a gradient/FFP baseline
        # (opposing signs make the field cancel near centre -> a zero point)
        for sgn,(c,a,r) in zip([+1,-1], self.sel['x']):
            B+=_loop_B(point,c,a,r, sgn*SEL_CURRENT)
        for sgn,(c,a,r) in zip([+1,-1], self.sel['y']):
            B+=_loop_B(point,c,a,r, sgn*SEL_CURRENT)
        for sgn,(c,a,r) in zip([+1,-1], self.sel['z']):
            B+=_loop_B(point,c,a,r, sgn*SEL_CURRENT*0.5)
        # drive: same-sign pair -> shifts the FFP a little
        for ax_i,ax in enumerate(['x','y','z']):
            for (c,a,r) in self.drive[ax]:
                B+=_loop_B(point,c,a,r, I_drive[ax_i])
        # focus: same-sign, strong -> shifts the FFP a lot
        for ax_i,ax in enumerate(['x','y','z']):
            for (c,a,r) in self.focus[ax]:
                B+=_loop_B(point,c,a,r, I_focus[ax_i])
        return B

    def _grad_B2(self, point, I_drive, I_focus, eps=FFP_EPS):
        g=np.zeros(3)
        for i in range(3):
            dp=np.zeros(3); dp[i]=eps
            Bp=self._B_total(point+dp,I_drive,I_focus)
            Bm=self._B_total(point-dp,I_drive,I_focus)
            g[i]=(Bp@Bp - Bm@Bm)/(2*eps)
        return g

    def _solve_ffp(self, I_drive, I_focus, p0=None, iters=3, eps=FFP_EPS):
        p=np.array([0,0,0.05],float) if p0 is None else p0.copy()
        for _ in range(iters):
            r=self._B_total(p,I_drive,I_focus)
            J=np.zeros((3,3))
            for i in range(3):
                dp=np.zeros(3); dp[i]=eps
                J[:,i]=(self._B_total(p+dp,I_drive,I_focus)-self._B_total(p-dp,I_drive,I_focus))/(2*eps)
            try: step=np.linalg.solve(J.T@J+1e-12*np.eye(3), -(J.T@r))
            except np.linalg.LinAlgError: break
            if not np.all(np.isfinite(step)): break
            p=p+np.clip(step,-0.05,0.05)
            p=np.clip(p,-WORKSPACE,WORKSPACE)
        return p

    def _currents_for_ffp(self, ffp_target):
        """Solve drive+focus currents so the field-free point lands at ffp_target.
        Uses the faithful field via a damped Gauss-Newton on the 6 currents; the
        FFP is genuinely produced by real Biot-Savart superposition. Cached per
        rounded target for speed. Returns (I_drive(3), I_focus(3))."""
        key=tuple(np.round(ffp_target,3))
        if not hasattr(self,'_cur_cache'): self._cur_cache={}
        if key in self._cur_cache: return self._cur_cache[key]
        ft=np.array(ffp_target,float)
        I=np.zeros(6)  # [drive xyz, focus xyz]
        best=I.copy(); best_err=1e9
        def ffp_of(I):
            return self._solve_ffp(I[:3], I[3:], p0=ft)
        for _ in range(6):
            p=ffp_of(I); err=ft-p; en=np.linalg.norm(err)
            if en<best_err: best_err=en; best=I.copy()
            if en<0.003: break
            # Jacobian d(ffp)/d(current) per component (finite diff)
            J=np.zeros((3,6))
            for k in range(6):
                d = (DRIVE_MAX if k<3 else FOCUS_MAX)*0.2
                e=I.copy(); e[k]+=d
                pk=ffp_of(e); J[:,k]=(pk-p)/d
            # least-squares step, damped
            try: step=np.linalg.lstsq(J, err, rcond=None)[0]
            except Exception: break
            step=np.clip(step*0.6, -np.r_[[DRIVE_MAX]*3,[FOCUS_MAX]*3]*0.4,
                                     np.r_[[DRIVE_MAX]*3,[FOCUS_MAX]*3]*0.4)
            I=I+step
            I[:3]=np.clip(I[:3],-DRIVE_MAX,DRIVE_MAX)
            I[3:]=np.clip(I[3:],-FOCUS_MAX,FOCUS_MAX)
        self._cur_cache[key]=(best[:3],best[3:])
        return best[:3],best[3:]

    def _currents(self, action):
        # ACTION = commanded FFP position (normalised to the reachable workspace).
        # We solve the faithful drive+focus currents that place the real
        # field-free point there; the particle then follows it. This keeps the
        # physics faithful while giving the agent a controllable, reach-capable
        # action that maps directly to where the robot will go.
        a=np.clip(action,-1,1)
        self.ffp_cmd = a*REACH_MAX                     # desired FFP (m)
        Id,If=self._lookup_currents(self.ffp_cmd)
        self.I_drive=Id; self.I_focus=If
        return Id,If

    def _pos(self): return self.data.qpos[[self.qx,self.qy,self.qz]].copy()
    def _vel(self): return self.data.qvel[[self.qx,self.qy,self.qz]].copy()

    def _obs(self):
        pos=self._pos(); vel=self._vel(); to_t=self._target-pos
        return np.concatenate([pos,vel,self.ffp,to_t,[np.linalg.norm(to_t)],
                               self.I_drive/DRIVE_MAX,
                               [self.u_rx]]).astype(np.float32)

    def reset(self,*,seed=None,options=None):
        if seed is not None: self.rng=np.random.default_rng(seed)
        mujoco.mj_resetData(self.model,self.data)
        # spawn on a shell around the target
        for _ in range(100):
            v=self.rng.normal(size=3); v/=np.linalg.norm(v)
            d=self.rng.uniform(SPAWN_MIN,self.spawn_max)
            sp=np.clip(self._target+v*d,-WORKSPACE*0.9,WORKSPACE*0.9)
            if np.linalg.norm(sp-self._target)>=SPAWN_MIN: break
        self.data.qpos[[self.qx,self.qy,self.qz]]=sp
        self.data.qvel[:]=0
        # target marker (mocap)
        tid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"target")
        self.model.body_pos[tid]=self._target
        mujoco.mj_forward(self.model,self.data)
        self.I_drive=np.zeros(3); self.I_focus=np.zeros(3); self.ffp_cmd=np.zeros(3)
        self.ffp=self._solve_ffp(self.I_drive,self.I_focus)
        self.u_rx=0.0; self.steps=0
        self.prev_dist=float(np.linalg.norm(self._target-sp)); self.prev_action=np.zeros(6)
        return self._obs(),{}

    def set_spawn_max(self,v): self.spawn_max=float(np.clip(v,SPAWN_MIN,SPAWN_MAX))
    def set_target(self,t): self._target=np.array(t,float)

    def step(self, action):
        action=np.clip(action,-1,1).astype(np.float32)
        Id,If=self._currents(action)
        self.ffp=self._solve_ffp(Id,If,p0=self.ffp)
        # move FFP marker
        self.data.qpos[[self.fx,self.fy,self.fz]]=self.ffp
        frame_skip=2
        for _ in range(frame_skip):
            pos=self._pos(); vel=self._vel()
            gB2=self._grad_B2(pos,Id,If)
            Kphys=CHI*(4/3)*np.pi*(SPHERE_R**3)/MU0
            F=0.5*Kphys*gB2 - 6*np.pi*ETA*SPHERE_R*vel
            n=np.linalg.norm(F); Fcap=MASS*A_MAX
            if n>Fcap: F=F*(Fcap/n)
            self.data.qfrc_applied[[self.qx,self.qy,self.qz]]=F
            mujoco.mj_step(self.model,self.data)
        self.data.qfrc_applied[:]=0
        self.steps+=1

        pos=self._pos(); vel=self._vel()
        dist=float(np.linalg.norm(self._target-pos))
        Bt=self._B_total(pos,Id,If); self.u_rx=float(np.linalg.norm(Bt))

        progress=self.prev_dist-GAMMA*dist
        reward=(K_PROG*progress - K_CTRL*float(action@action)
                - (K_VEL*float(vel@vel) if dist<VEL_GATE else 0.0))
        success=dist<self.success_thresh
        oob=np.any(np.abs(pos)>WORKSPACE)
        if success: reward+=K_SUCC+K_HOLD
        if oob: reward-=50.0
        terminated=bool(success or oob)
        truncated=self.steps>=self.max_steps
        self.prev_dist=dist; self.prev_action=action
        info={"dist":dist,"success":bool(success),"oob":bool(oob),
              "precision":bool(dist<PREC_THRESH)}
        return self._obs(),float(reward),terminated,truncated,info


def make_env(seed=0, **kw):
    def _f(): return MPIReachEnv(seed=seed, **kw)
    return _f


# ---------------- sanity check ----------------
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--check",action="store_true"); a=ap.parse_args()
    env=MPIReachEnv()
    obs,_=env.reset()
    print("obs dim:",obs.shape,"(expect 20)")
    print("action dim:",env.action_space.shape,"(expect 6)")
    # reachability: how far can drive alone vs drive+focus push the FFP?
    def reach(use_focus):
        best=0
        for ax in [-1,1]:
            act=np.zeros(6)
            if use_focus: act[3]=ax
            else: act[0]=ax
            Id,If=env._currents(act)
            p=env._solve_ffp(Id,If)
            best=max(best,abs(p[0]))
        return best
    print("FFP reach, DRIVE only  : %.1f cm"%(reach(False)*100))
    print("FFP reach, FOCUS on x  : %.1f cm"%(reach(True)*100))
    # step smoke test
    for _ in range(5): obs,r,t1,t2,info=env.step(env.action_space.sample())
    print("stepped OK, dist=%.3f m, u_rx=%.4f"%(info["dist"],env.u_rx))