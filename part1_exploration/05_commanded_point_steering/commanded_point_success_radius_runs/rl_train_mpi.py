"""
Reinforcement learning for the 3D magnetic-microrobot steering task, using the
EXACT potential-based dense reward from Meeting 2 (ppo_mpi_scanner.py), extended
from 2D (ax,ay) to 3D (ax,ay,az):

    r = 10*progress
        - 0.02*(ax^2+ay^2+az^2)          # action-magnitude penalty
        - 0.01*||action - prev_action||^2 # smoothness penalty
        - 0.002*(vx^2+vy^2+vz^2)          # velocity penalty
        + bonus                           # +50 success / -50 out-of-bounds

    progress = prev_dist - dist           # potential Phi(s) = -dist_to_target
    success  : dist < TARGET_THRESH (0.02 m)
    OOB      : |x|,|y|,|z| > MAZE_LIMIT (0.17 m)

Trains a PPO agent (Stable-Baselines3) to discover the path to the target on
its own — no waypoints, no spline. The agent learns the coil->force->motion
mapping purely from this reward.

Usage:
  py rl_train_mpi.py --steps 200000            # train
  py rl_train_mpi.py --steps 200000 --algo sac # SAC instead of PPO
  py rl_train_mpi.py --eval-only --model rl_mpi_ppo  # just evaluate a saved model
"""
import argparse
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

M = 0.01
TARGET = np.array([-0.05, -0.05, 0.05])   # (-5,-5,+5) cm, matches easy_3d.xml
TARGET_THRESH = 0.02                        # 2 cm success radius (as in Meeting 2)
MAZE_LIMIT = 0.17                           # OOB boundary
MAX_STEPS_TRAIN = 300
MAX_STEPS_EVAL = 500
SPAWN_MIN = 0.07                            # min spawn distance (>=7 cm)
SPAWN_MAX = 0.14                            # max spawn distance (<=14 cm)

# reward coefficients — exactly as Meeting 2
K_PROGRESS = 10.0
K_ACTION   = 0.02
K_SMOOTH   = 0.01
K_VEL      = 0.002
BONUS_OK   = 50.0
BONUS_OOB  = 50.0


class MPIScanner3DEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, xml=str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d.xml"), max_steps=MAX_STEPS_TRAIN, seed=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.max_steps = max_steps
        self._sx = self.model.joint("sphere_slide_x").qposadr[0]
        self.rng = np.random.default_rng(seed)

        # action: 3 drive "currents" in [-1,1]  (mx,my,mz)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        # obs: sphere pos(3), sphere vel(3), vector-to-target(3), dist(1) = 10
        high = np.full(10, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.prev_dist = None
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.steps = 0

    def _spawn(self):
        v = self.rng.normal(size=3); v /= np.linalg.norm(v)
        d = self.rng.uniform(SPAWN_MIN, SPAWN_MAX)
        cand = TARGET + v * d
        # keep inside the cage interior
        cand = np.clip(cand, -0.16, 0.16)
        return cand

    def _obs(self):
        pos = self.data.qpos[self._sx:self._sx+3].copy()
        vel = self.data.qvel[self._sx:self._sx+3].copy()
        to_t = TARGET - pos
        dist = np.linalg.norm(to_t)
        return np.concatenate([pos, vel, to_t, [dist]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        spawn = self._spawn()
        self.data.qpos[self._sx:self._sx+3] = spawn
        self.data.qvel[self._sx:self._sx+3] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.prev_dist = np.linalg.norm(TARGET - spawn)
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.data.ctrl[0:3] = action
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        pos = self.data.qpos[self._sx:self._sx+3]
        vel = self.data.qvel[self._sx:self._sx+3]
        dist = float(np.linalg.norm(TARGET - pos))

        # ----- Meeting-2 reward, extended to 3D -----
        progress = self.prev_dist - dist
        act_pen = float(np.sum(action**2))
        smooth_pen = float(np.sum((action - self.prev_action)**2))
        vel_pen = float(np.sum(vel**2))
        reward = (K_PROGRESS * progress
                  - K_ACTION * act_pen
                  - K_SMOOTH * smooth_pen
                  - K_VEL * vel_pen)

        terminated = False
        success = dist < TARGET_THRESH
        oob = np.any(np.abs(pos) > MAZE_LIMIT)
        if success:
            reward += BONUS_OK
            terminated = True
        elif oob:
            reward -= BONUS_OOB
            terminated = True

        truncated = self.steps >= self.max_steps
        self.prev_dist = dist
        self.prev_action = action
        info = {"dist": dist, "success": bool(success), "oob": bool(oob)}
        return self._obs(), float(reward), terminated, truncated, info


def make_env(seed=0, max_steps=MAX_STEPS_TRAIN):
    def _f():
        return MPIScanner3DEnv(max_steps=max_steps, seed=seed)
    return _f


def evaluate(model, episodes=200, seed=1000):
    env = MPIScanner3DEnv(max_steps=MAX_STEPS_EVAL, seed=seed)
    succ = 0; oob = 0; dists = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
        succ += int(info["success"]); oob += int(info["oob"]); dists.append(info["dist"])
    return succ/episodes, oob, float(np.mean(dists))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--model", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=200)
    args = ap.parse_args()

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

    name = args.model or f"rl_mpi_{args.algo}"

    if args.eval_only:
        Algo = PPO if args.algo == "ppo" else SAC
        model = Algo.load(name)
        sr, oob, md = evaluate(model, args.eval_episodes)
        print(f"[eval] success {sr*100:.1f}%  oob {oob}  mean_final_dist {md:.4f} m")
        return

    if args.algo == "ppo":
        venv = SubprocVecEnv([make_env(seed=i) for i in range(args.n_envs)]) \
               if args.n_envs > 1 else DummyVecEnv([make_env(0)])
        model = PPO("MlpPolicy", venv, verbose=1, n_steps=2048,
                    batch_size=256, gae_lambda=0.95, gamma=0.99,
                    ent_coef=0.0, vf_coef=1.0, learning_rate=3e-4,
                    policy_kwargs=dict(net_arch=[128, 128]))
    else:
        env = MPIScanner3DEnv(seed=0)
        model = SAC("MlpPolicy", env, verbose=1, buffer_size=200000,
                    batch_size=256, gamma=0.99, learning_rate=3e-4,
                    policy_kwargs=dict(net_arch=[256, 256]))

    model.learn(total_timesteps=args.steps, progress_bar=False)
    model.save(name)
    print(f"saved {name}.zip")

    sr, oob, md = evaluate(model, args.eval_episodes)
    print(f"[eval] success {sr*100:.1f}%  oob {oob}  mean_final_dist {md:.4f} m")


if __name__ == "__main__":
    main()
    