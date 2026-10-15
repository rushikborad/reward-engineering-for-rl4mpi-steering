"""Check close() method in ppo_mpi_scanner.py"""
with open('ppo_mpi_scanner.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if 'def close' in line or 'renderer' in line or 'self.viewer' in line.lower():
        print(f"Line {i+1}: {line.rstrip()}")