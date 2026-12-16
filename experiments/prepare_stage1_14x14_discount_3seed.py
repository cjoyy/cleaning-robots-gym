"""Prepare matched 14x14 gamma/GAE ablations on the three diagnosed seeds."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "kaggle/s1-14x14-final7-ent003-np-s0-40m"
SOURCE = (BASE / "train.py").read_text(encoding="utf-8")
CONFIG = json.loads((BASE / "task.json").read_text(encoding="utf-8"))
BASE_ARGS = json.loads((BASE / "launch_args.json").read_text(encoding="utf-8"))
assert SOURCE.count("gamma=.995, gae_lambda=args.gae_lambda") == 1
assert BASE_ARGS[BASE_ARGS.index("--gae-lambda") + 1] == ".995"
assert BASE_ARGS[BASE_ARGS.index("--final-ent-coef") + 1] == "0.003"
assert CONFIG["move_cost"] == 0.005 and CONFIG["stay_cost"] == 0
assert CONFIG["observation_mode"] == "local"

VARIANTS = (
    ("gamma999", ".999", ".995"),
    ("gae999", ".995", ".999"),
    ("gamma999-gae999", ".999", ".999"),
)
SEEDS = (4, 6, 9)
OWNERS = ("chevin77", "moochy", "chevin77", "moochy", "chevin77",
          "moochy", "chevin77", "moochy", "chevin77")
GPU_SLOTS = {"chevin77": 0, "moochy": 0}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


records = []
for index, (variant, gamma, gae_lambda) in enumerate(VARIANTS):
    source = SOURCE.replace("gamma=.995, gae_lambda=args.gae_lambda",
                            f"gamma={gamma}, gae_lambda=args.gae_lambda")
    compile(source, f"stage1_14x14_{variant}.py", "exec")
    for seed in SEEDS:
        owner = OWNERS[len(records)]
        slug = f"s1-14x14-final7-ent003-np-{variant}-s{seed}-40m"
        folder = ROOT / "kaggle" / slug
        folder.mkdir(parents=True, exist_ok=False)
        args = list(BASE_ARGS)
        for option, value in (
            ("--seed", str(seed)),
            ("--gae-lambda", gae_lambda),
            ("--run-name", slug),
            ("--output-root", "/kaggle/working/stage1_14x14_discount"),
        ):
            args[args.index(option) + 1] = value

        code = "import subprocess,sys\nfrom pathlib import Path\n"
        code += ("subprocess.run([sys.executable,'-m','pip','install','-q',"
                 "'stable-baselines3==2.9.2','gymnasium==1.2.0',"
                 "'matplotlib'],check=True)\n")
        code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(CONFIG)) + ")\n"
        code += "Path('/kaggle/working/train.py').write_text(" + repr(source) + ")\n"
        code += ("subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+"
                 + repr(args) + ",check=True)\n")
        notebook = {
            "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": code.splitlines(True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5,
        }
        gpu = GPU_SLOTS[owner] < 2
        GPU_SLOTS[owner] += int(gpu)
        metadata = {
            "id": f"{owner}/{slug}", "title": slug, "code_file": "run.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }
        (folder / "train.py").write_text(source, encoding="utf-8")
        for name, value in (("run.ipynb", notebook), ("task.json", CONFIG),
                            ("launch_args.json", args), ("kernel-metadata.json", metadata)):
            write_json(folder / name, value)
        records.append({
            "id": metadata["id"], "seed": seed, "variant": variant,
            "gamma": float(gamma), "gae_lambda": float(gae_lambda),
            "grid": 14, "horizon": 2000, "timesteps": 40000000,
            "entropy_start": 0.03, "entropy_end": 0.003,
            "move_cost": 0.005, "stay_cost": 0.0,
            "observation_mode": "local", "training_device": "cpu",
            "gpu_session": gpu, "eval_frequency": 1000000,
            "checkpoint_frequency": 5000000,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "status": "prepared",
        })

report = ROOT / "reports/stage1_14x14_discount_3seed"
report.mkdir(parents=True, exist_ok=True)
write_json(report / "batch.json", records)
print(f"Prepared {len(records)} runs in {report}")
