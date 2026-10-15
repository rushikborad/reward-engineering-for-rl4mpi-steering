"""
Run this script once to fix ppo_mpi_scanner.py.
Place this file in the same folder as ppo_mpi_scanner.py then run:
    python fix_ppo.py
"""

with open('ppo_mpi_scanner.py', 'r', encoding='utf-8') as f:
    content = f.read()

original = content

# Fix 1 — remove progress_bar=True (needs tqdm/rich not installed)
content = content.replace(
    'model.learn(total_timesteps=int(total_timesteps), callback=cb, progress_bar=True)',
    'model.learn(total_timesteps=int(total_timesteps), callback=cb)'
)

# Fix 2 — fix self.renderer (attribute does not exist, should be self.viewer)
content = content.replace(
    'if self.renderer is not None:',
    'if self.viewer is not None:'
)

# Fix 3 — reward rescaling divide by 50
old_reward = '        if out_of_bounds:\n            reward -= 50.0\n\n        terminated'
new_reward = '        if out_of_bounds:\n            reward -= 50.0\n\n        # FIX: rescale reward to [-1, +1] for stable critic training\n        reward = reward / 50.0\n\n        terminated'
content = content.replace(old_reward, new_reward)

# Fix 4 — vf_coef 0.5 -> 0.7 and add clip_range_vf
content = content.replace(
    '        vf_coef=0.5,\n        max_grad_norm=0.5,',
    '        vf_coef=0.7,\n        clip_range_vf=0.2,\n        max_grad_norm=0.5,'
)

# Fix 5 — default timesteps 50000 -> 100000
content = content.replace(
    'default=50000',
    'default=100000'
)

# Save
with open('ppo_mpi_scanner.py', 'w', encoding='utf-8') as f:
    f.write(content)

# Report what changed
print('=' * 50)
print('Fix 1 progress_bar removed :', 'progress_bar=True' not in content)
print('Fix 2 renderer->viewer      :', 'self.renderer' not in content)
print('Fix 3 reward /50.0          :', 'reward / 50.0' in content)
print('Fix 4 vf_coef=0.7           :', 'vf_coef=0.7' in content)
print('Fix 4 clip_range_vf=0.2     :', 'clip_range_vf=0.2' in content)
print('Fix 5 timesteps=100000      :', 'default=100000' in content)
print('=' * 50)

all_ok = (
    'progress_bar=True' not in content and
    'self.renderer' not in content and
    'reward / 50.0' in content and
    'vf_coef=0.7' in content and
    'clip_range_vf=0.2' in content and
    'default=100000' in content
)

if all_ok:
    print('ALL FIXES APPLIED SUCCESSFULLY')
    print('Now run: python ppo_mpi_scanner.py --train')
else:
    print('WARNING: some fixes did not apply')
    print('Check if ppo_mpi_scanner.py is in the same folder as this script')