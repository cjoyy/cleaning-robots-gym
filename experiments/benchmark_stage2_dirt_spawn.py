"""Compare the scalar and NumPy dirt spawn loops on the same Kaggle CPU."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from benchmark_stage1_vecenv import run
from stable_baselines3.common.monitor import Monitor
import train
import train_numpy


class LogicalDraws:
    """Supply the same movement, energy, spawn and increment draws to either loop."""

    def __init__(self, generator, size, probability, move_draw, motion_seed):
        self.events = generator.random(size)
        self.increments = iter(generator.random(np.count_nonzero(self.events < probability)))
        self.has_move_draw = move_draw
        self.event_index = 0
        self.motion = np.random.default_rng(motion_seed)

    def random(self, size=None):
        if self.has_move_draw:
            assert size is None
            self.has_move_draw = False
            return self.motion.random()
        if size is None:
            result = self.events[self.event_index]
            self.event_index += 1
            return result
        assert size == len(self.events) and self.event_index == 0
        self.event_index = size
        return self.events

    def uniform(self, low, high):
        if (low, high) == (0., .05):
            return low + (high - low) * next(self.increments)
        return self.motion.uniform(low, high)


def verify_transitions(config, optimized):
    first = train.StandaloneCleaningRobotEnv(config)
    second = train_numpy.StandaloneCleaningRobotEnv(optimized)
    count = 0
    rng = np.random.default_rng(2026)
    try:
        for seed in (0, 1):
            np.testing.assert_array_equal(first.reset(seed=seed)[0], second.reset(seed=seed)[0])
            for action in rng.integers(0, 7, size=config.max_steps):
                move_draw = False
                if action < 4:
                    dr, dc = first.DELTAS[action]
                    move_draw = first._valid((first.pos[0] + dr, first.pos[1] + dc))
                draw_seed = int(rng.integers(2**32))
                args = (len(first.cleanable_cells), config.dirt_spawn_probability,
                        move_draw, draw_seed)
                for env in (first, second):
                    env.np_random = LogicalDraws(np.random.default_rng(draw_seed), *args)
                a = first.step(action)
                b = second.step(action)
                np.testing.assert_array_equal(a[0], b[0])
                assert a[1:] == b[1:] and first.dirt == second.dirt
                assert first.pos == second.pos and first.battery == second.battery
                assert all(env.np_random.event_index == len(env.cleanable_cells)
                           and next(env.np_random.increments, None) is None for env in (first, second))
                count += 1
        return count
    finally:
        first.close()
        second.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(args.task.read_text())
    config, optimized = train.TaskConfig(**cfg), train_numpy.TaskConfig(**cfg)
    verified = verify_transitions(config, optimized)

    def scalar():
        return train.TrainingRewardScale(Monitor(train.StandaloneCleaningRobotEnv(config)))

    def numpy_spawn():
        return train_numpy.TrainingRewardScale(Monitor(train_numpy.StandaloneCleaningRobotEnv(optimized)))

    factories = {'scalar': scalar, 'numpy': numpy_spawn}
    rows = []
    for seed, order in [(0, ('scalar', 'numpy')), (1, ('numpy', 'scalar'))]:
        for variant in order:
            row = run(factories[variant], 'dummy', seed, 32768)
            row['spawn_variant'] = variant
            rows.append(row)
            print(json.dumps(row), flush=True)
    medians = {variant: {
        field: median(r[field] for r in rows if r['spawn_variant'] == variant)
        for field in ('steps_per_second', 'learn_seconds', 'rollout_seconds', 'update_seconds')}
        for variant in factories}
    args.output.write_text(json.dumps(dict(grid=14, stage=2, backend='dummy', n_envs=8,
                                         cpu_affinity=len(os.sched_getaffinity(0)),
                                         matched_logical_transitions=verified,
                                         seeded_rng_order_changed=True,
                                         medians=medians, runs=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
