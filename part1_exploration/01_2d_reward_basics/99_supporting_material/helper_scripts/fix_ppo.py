with open('ppo_mpi_scanner.py', 'r', encoding='utf-8') as f:
    content = f.read()

original = content

content = content.replace(
    'model.learn(total_timesteps=int(total_timesteps), callback=cb, progress_bar=True)',
    'model.learn(total_timesteps=int(total_timesteps), callback=cb)'
)

content = content.replace(
    'if self.renderer is not None:',
    'if self.viewer is not None:'
)

old_reward = '        if out_of_bounds:\n            reward -= 50.0\n\n        terminated'
new_reward = '        if out_of_bounds:\n            reward -= 50.0\n\n        # FIX: rescale reward to [-1, +1] for stable critic training\n        reward = reward / 50.0\n\n        terminated'
content = content.replace(old_reward, new_reward)

content = content.replace(
    '        vf_coef=0.5,\n        max_grad_norm=0.5,',
    '        vf_coef=0.7,\n        clip_range_vf=0.2,\n        max_grad_norm=0.5,'
)

content = content.replace(
    'default=50000',
    'default=100000'
)

with open('ppo_mpi_scanner.py', 'w', encoding='utf-8') as f:
    f.write(content)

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
