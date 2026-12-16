"""Prepare fixed-update self-imitation pilots from baseline 14x14 last models."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "kaggle/s1-14x14-final7-ent003-np-s0-40m"
ENV_SOURCE = (BASE / "train.py").read_text(encoding="utf-8")
DISTILL_SOURCE = (ROOT / "distill_stage1_14x14_last.py").read_text(encoding="utf-8")
CONFIG = json.loads((BASE / "task.json").read_text(encoding="utf-8"))
assert CONFIG["move_cost"] == 0.005 and CONFIG["stay_cost"] == 0
assert CONFIG["observation_mode"] == "local"
compile(DISTILL_SOURCE, "distill_stage1_14x14_last.py", "exec")

records = []
for seed, gpu in ((4, False), (6, False), (9, False)):
    parent_slug = f"s1-14x14-final7-ent003-np-s{seed}-40m"
    parent_model = next((ROOT / "logs/kaggle/stage1_14x14_final7_numpy_10seed" /
                         f"seed{seed}").rglob("last_model.zip"))
    parent_hash = hashlib.sha256(parent_model.read_bytes()).hexdigest()
    slug = f"s1-14x14-final7-ent003-np-distill-s{seed}-250u"
    folder = ROOT / "kaggle" / slug
    folder.mkdir(parents=True, exist_ok=True)
    code = "import hashlib,subprocess,sys\nfrom pathlib import Path\n"
    code += ("subprocess.run([sys.executable,'-m','pip','install','-q',"
             "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n")
    code += "Path('/kaggle/working/train.py').write_text(" + repr(ENV_SOURCE) + ")\n"
    code += "Path('/kaggle/working/distill.py').write_text(" + repr(DISTILL_SOURCE) + ")\n"
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(CONFIG)) + ")\n"
    code += "models=list(Path('/kaggle/input').rglob('last_model.zip'))\n"
    code += "assert len(models)==1,models\n"
    code += f"assert hashlib.sha256(models[0].read_bytes()).hexdigest()=={parent_hash!r}\n"
    args = ["--model", "__INPUT_MODEL__", "--config", "/kaggle/working/task.json",
            "--seed", str(seed), "--run-name", slug,
            "--output-root", "/kaggle/working/stage1_14x14_distill",
            "--trials", "50", "--updates", "250", "--batch-size", "256",
            "--learning-rate", "0.00003"]
    code += "args=" + repr(args) + "\n"
    code += "args[args.index('--model')+1]=str(models[0])\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/distill.py']+args,check=True)\n"
    notebook = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": code.splitlines(True)}],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    metadata = {"id": f"moochy/{slug}", "title": slug, "code_file": "run.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [f"moochy/{parent_slug}"]}
    for name, value in (("run.ipynb", notebook), ("task.json", CONFIG),
                        ("launch_args.json", args), ("kernel-metadata.json", metadata)):
        (folder / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    (folder / "train.py").write_text(ENV_SOURCE, encoding="utf-8")
    (folder / "distill.py").write_text(DISTILL_SOURCE, encoding="utf-8")
    records.append({"id": metadata["id"], "seed": seed,
                    "parent_kernel": f"moochy/{parent_slug}",
                    "parent_model_sha256": parent_hash,
                    "method": "post_PPO_successful_rollout_distillation",
                    "sample_trials": 50, "imitation_updates": 250,
                    "batch_size": 256, "actor_learning_rate": 3e-5,
                    "move_cost": 0.005, "stay_cost": 0,
                    "distill_source_sha256": hashlib.sha256(DISTILL_SOURCE.encode()).hexdigest(),
                    "status": "prepared"})

report = ROOT / "reports/stage1_14x14_argmax_convergence"
report.mkdir(parents=True, exist_ok=True)
(report / "distill_batch.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print(f"Prepared {len(records)} distillation runs")
