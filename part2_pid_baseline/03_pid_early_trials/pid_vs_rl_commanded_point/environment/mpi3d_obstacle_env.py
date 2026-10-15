"""
MPIScannerObstacleEnv — an obstacle-avoidance variant where a straight-line
controller (PID) FAILS and a learned policy (RL) can WIN by routing around.

Design so RL can genuinely beat PID:
  1. A WALL obstacle sits between the spawn region and the target, blocking the
     direct path. The sphere is repelled from the wall (soft collision force),
     so driving straight into it stalls.
  2. The agent gets OBSTACLE AWARENESS in the observation: the vector from the
     sphere to the nearest point on the wall, plus its signed penetration.
  3. A COLLISION / PROXIMITY PENALTY in the reward discourages pushing into the
     wall and rewards going around it.
  4. The target is placed on the far side of the wall from most spawns, so the
     straight line is usually blocked -> a detour is required.

A classical PID (no obstacle term) drives straight at the target and jams
against the wall; an RL agent that sees the wall + is penalised for hitting it
can learn to go around. Everything else (FFP-following physics, reward shaping,
success/termination) matches mpi3d_env.

Usage (train):
  py mpi3d_train_tb.py --algo sac --steps 200000 --success-cm 1 \
      --env obstacle          # (train script patched to pass --env)
"""
import numpy as np
import mujoco
from mpi3d_env import (MPIScanner3DEnv, TARGET, FFP_RANGE, FFP_SMOOTH_ALPHA,
                       K_FFP, ETA, SPHERE_R, MASS, A_MAX, MAZE_LIMIT,
                       K_PROGRESS, K_ACTION, K_SMOOTH, K_VEL, BONUS_OK, BONUS_OOB,
                       SPAWN_MIN, SPAWN_MAX)
from gymnasium import spaces

# ---- wall obstacle geometry (a slab in the y=WALL_Y plane, with a TOP GAP) ----
WALL_Y      = 0.0            # wall lies in the plane y = 0
WALL_HALF_T = 0.012          # half-thickness in y
WALL_X_HALF = 0.16           # extent in x (full width)
WALL_Z_LO   = -0.16          # wall covers from bottom ...
WALL_Z_HI   = 0.09           # ... up to z=+0.09  (GAP is above this -> go over the top)
WALL_PUSH_K = 400.0          # strong repulsion: straight push cannot pass through
WALL_MARGIN = SPHERE_R

# reward terms for obstacle behaviour
K_WALL_PEN  = 8.0            # penalty per metre of penetration into the wall
K_NEAR_PEN  = 0.5           # mild penalty for hugging the wall surface


def _wall_penetration(pos):
    """Signed penetration depth into the wall slab (>0 means inside the slab
    region, i.e. colliding); also returns the nearest-surface normal offset."""
    # inside slab in x and z, and within half-thickness in y => colliding
    in_x = abs(pos[0]) < WALL_X_HALF
    in_z = WALL_Z_LO < pos[2] < WALL_Z_HI
    dy = abs(pos[1]-WALL_Y)
    pen = (WALL_HALF_T + WALL_MARGIN) - dy      # >0 if within margin of the slab
    colliding = in_x and in_z and pen > 0
    return (pen if colliding else 0.0), in_x and in_z


class MPIScannerObstacleEnv(MPIScanner3DEnv):
    def __init__(self, xml=str(__import__("pathlib").Path(__file__).resolve().parent / "easy_3d_obstacle.xml"), curriculum=True, **kw):
        super().__init__(xml=xml, **kw)
        # obs is 3 longer: add nearest-wall vector(3) => 16+3 = 19
        high = np.full(19, np.inf, np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.curriculum = curriculum
        self._cur = 0.0            # 0 = easiest (spawn just above gap), 1 = full near-side
        self._succ_hist = []       # recent successes to advance curriculum

    def set_curriculum(self, level):
        self._cur = float(np.clip(level, 0.0, 1.0))

    def _spawn(self):
        # Curriculum: at level 0 the sphere spawns just above the gap on the far
        # side path (easy: descend to target). As level -> 1, spawns move back to
        # the full near-side region (hard: must find the up-and-over route).
        if self.curriculum:
            L = self._cur
            # easy anchor: above the gap, slightly toward far side
            easy = np.array([TARGET[0], -0.01, WALL_Z_HI+0.05])
            # hard: random near-side point 7-14 cm from target
            for _ in range(100):
                v=self.rng.normal(size=3); v/=np.linalg.norm(v)
                d=self.rng.uniform(SPAWN_MIN,SPAWN_MAX)
                hard=np.clip(TARGET+v*d,-0.16,0.16)
                if hard[1]>WALL_HALF_T+0.02: break
            else:
                hard=np.clip(TARGET+np.array([0,0.11,0]),-0.16,0.16)
            sp = (1-L)*easy + L*hard
            # small jitter so it's not a single point
            sp = sp + self.rng.normal(scale=0.01*(0.3+L), size=3)
            return np.clip(sp,-0.16,0.16)
        # non-curriculum: full near-side spawns
        for _ in range(100):
            v=self.rng.normal(size=3); v/=np.linalg.norm(v)
            d=self.rng.uniform(SPAWN_MIN,SPAWN_MAX)
            cand=np.clip(TARGET+v*d,-0.16,0.16)
            if cand[1]>WALL_HALF_T+0.02: return cand
        return np.clip(TARGET+np.array([0,0.11,0]),-0.16,0.16)

    def _wall_vec(self, pos):
        """Vector from sphere to nearest point on the wall plane (for the obs)."""
        # nearest point on the slab mid-plane in y, clamped x/z to slab extent
        nx = np.clip(pos[0], -WALL_X_HALF, WALL_X_HALF)
        nz = np.clip(pos[2], WALL_Z_LO, WALL_Z_HI)
        near = np.array([nx, WALL_Y, nz])
        return near - pos

    def _obs(self, u_rx, ffp_cmd):
        pos=self.data.qpos[self._sx:self._sx+3].copy()
        vel=self.data.qvel[self._sx:self._sx+3].copy()
        to_t=TARGET-pos
        wv=self._wall_vec(pos)
        return np.concatenate([pos,vel,self.ffp,to_t,[u_rx],
                               ffp_cmd/FFP_RANGE, wv]).astype(np.float32)

    def _path_goal(self, pos):
        """Return the current sub-goal for progress shaping. On the near side of
        the wall and below the gap, the sub-goal is the gap opening (up & over);
        once across the wall, the sub-goal is the target itself. This makes the
        detour the reward-increasing direction, so RL can discover it."""
        gap_z = WALL_Z_HI + 0.03          # aim just above the wall top
        if pos[1] > WALL_HALF_T and pos[2] < gap_z:
            # near side, still too low -> head to the gap opening above the wall
            return np.array([np.clip(pos[0],-0.1,0.1), 0.0, gap_z])
        return TARGET.copy()

    def step(self, action):
        action=np.clip(action,-1,1).astype(np.float32)
        ffp_cmd = action*FFP_RANGE
        self.ffp = FFP_SMOOTH_ALPHA*self.ffp + (1-FFP_SMOOTH_ALPHA)*ffp_cmd
        dt=self.model.opt.timestep*self.frame_skip

        pos0=self.data.qpos[self._sx:self._sx+3].copy()
        subgoal=self._path_goal(pos0)
        prev_sg = float(np.linalg.norm(subgoal-pos0))

        pen_max=0.0
        for _ in range(self.frame_skip):
            pos=self.data.qpos[self._sx:self._sx+3]
            vel=self.data.qvel[self._sx:self._sx+3]
            d = pos-self.ffp
            Fmag = -K_FFP*d
            Fdrag= -6*np.pi*ETA*SPHERE_R*vel
            pen, in_face = _wall_penetration(pos)
            Fwall=np.zeros(3)
            if pen>0:
                sign = 1.0 if pos[1]>=WALL_Y else -1.0
                Fwall[1] = sign*WALL_PUSH_K*pen
                pen_max=max(pen_max,pen)
            F=Fmag+Fdrag+Fwall
            Fclip=MASS*A_MAX; n=np.linalg.norm(F)
            if n>Fclip: F=F*(Fclip/n)
            self.data.qfrc_applied[self._sx:self._sx+3]=F
            mujoco.mj_step(self.model,self.data)
        self.data.qfrc_applied[self._sx:self._sx+3]=0.0
        self.steps+=1

        pos=self.data.qpos[self._sx:self._sx+3]
        vel=self.data.qvel[self._sx:self._sx+3]
        dist=float(np.linalg.norm(TARGET-pos))
        u_rx=self._u_rx_ffp(pos,dt)

        # progress measured toward the current SUB-GOAL (path-aware shaping)
        sg_now=float(np.linalg.norm(self._path_goal(pos)-pos))
        progress = prev_sg - sg_now
        reward=(K_PROGRESS*progress - K_ACTION*float(action@action)
                - K_SMOOTH*float((action-self.prev_action)@(action-self.prev_action))
                - K_VEL*float(vel@vel)
                - K_WALL_PEN*pen_max)
        terminated=False
        success = dist<self.success_thresh
        oob = np.any(np.abs(pos)>MAZE_LIMIT)
        if success: reward+=BONUS_OK; terminated=True
        elif oob:   reward-=BONUS_OOB; terminated=True
        truncated=self.steps>=self.max_steps
        self.prev_dist=dist; self.prev_action=action
        info={"dist":dist,"success":bool(success),"oob":bool(oob),
              "wall_pen":float(pen_max)}
        return self._obs(u_rx,ffp_cmd), float(reward), terminated, truncated, info


def make_obstacle_env(seed=0, max_steps=300, success_thresh=0.02):
    def _f(): return MPIScannerObstacleEnv(max_steps=max_steps,
                                           success_thresh=success_thresh, seed=seed)
    return _f