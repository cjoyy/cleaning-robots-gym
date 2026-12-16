"""Compare the original and NumPy static environment on the same actions."""
import ast
import json
from pathlib import Path
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

ROOT = Path(__file__).resolve().parent
paths = [ROOT / 'kaggle/s1-14x14-final7-ent003-s0-40m/train.py',
         ROOT / 'kaggle/s1-14x14-final7-ent003-np-s0-40m/train.py']

def load(path, name):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name in ('TaskConfig', 'ArrayDirt', 'StandaloneCleaningRobotEnv')]
    from dataclasses import dataclass
    namespace = {'np': np, 'gym': gym, 'spaces': spaces, 'dataclass': dataclass, '__name__': name}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

old, new = [load(path, f'stage1_comparison_{i}') for i, path in enumerate(paths)]
config = json.loads((paths[0].parent / 'task.json').read_text(encoding='utf-8'))
for map_seed in [2026, 17]:
    config['map_seed'] = map_seed
    a, b = old['StandaloneCleaningRobotEnv'](old['TaskConfig'](**config)), new['StandaloneCleaningRobotEnv'](new['TaskConfig'](**config))
    oa, ia = a.reset(seed=3)
    ob, ib = b.reset(seed=3)
    np.testing.assert_array_equal(oa, ob)
    assert ia == ib
    rng = np.random.default_rng(map_seed)
    for step in range(4000):
        action = int(rng.integers(7))
        oa, ra, ta, xa, ia = a.step(action)
        ob, rb, tb, xb, ib = b.step(action)
        np.testing.assert_array_equal(oa, ob)
        assert (ra, ta, xa, ia) == (rb, tb, xb, ib), (map_seed, step, action)
        assert a.dirt == dict(b.dirt.items())
        if xa:
            oa, ia = a.reset(seed=step)
            ob, ib = b.reset(seed=step)
            np.testing.assert_array_equal(oa, ob)
            assert ia == ib
    a.close()
    b.close()
print('Equivalent: 2 maps x 4,000 transitions, observations, rewards and info match exactly')

actions = np.random.default_rng(99).integers(0, 7, size=30000)
times = []
for module in (old, new):
    env = module['StandaloneCleaningRobotEnv'](module['TaskConfig'](**config))
    env.reset(seed=99)
    start = time.perf_counter()
    for action in actions:
        _, _, _, truncated, _ = env.step(int(action))
        if truncated:
            env.reset(seed=99)
    times.append(time.perf_counter() - start)
    env.close()
print(f'Step microbenchmark: original={times[0]:.3f}s numpy={times[1]:.3f}s speedup={times[0]/times[1]:.2f}x')
