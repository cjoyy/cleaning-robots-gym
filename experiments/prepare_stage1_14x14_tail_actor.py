"""Prepare fixed-budget actor/entropy tail stabilization on matched 14x14 seeds."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "kaggle/s1-14x14-final7-ent003-np-s0-40m"
SOURCE = (BASE / "train.py").read_text(encoding="utf-8")
CONFIG = json.loads((BASE / "task.json").read_text(encoding="utf-8"))
BASE_ARGS = json.loads((BASE / "launch_args.json").read_text(encoding="utf-8"))
assert CONFIG["move_cost"] == 0.005 and CONFIG["stay_cost"] == 0
assert BASE_ARGS[BASE_ARGS.index("--gae-lambda") + 1] == ".995"
assert BASE_ARGS[BASE_ARGS.index("--final-ent-coef") + 1] == "0.003"


def replace_once(old, new):
    global SOURCE
    assert SOURCE.count(old) == 1, (old, SOURCE.count(old))
    SOURCE = SOURCE.replace(old, new)


TAIL_PPO = '''class TailStablePPO(PPO):
    """Use the baseline critic LR and taper only actor LR over the last 25%."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        actor = list(self.policy.mlp_extractor.policy_net.parameters()) + list(self.policy.action_net.parameters())
        critic = list(self.policy.mlp_extractor.value_net.parameters()) + list(self.policy.value_net.parameters())
        all_ids = {id(p) for p in self.policy.parameters()}
        actor_ids = {id(p) for p in actor}
        critic_ids = {id(p) for p in critic}
        assert actor_ids.isdisjoint(critic_ids)
        assert actor_ids | critic_ids == all_ids, "Unclassified policy parameters"
        initial_lr = self.policy.optimizer.param_groups[0]['lr']
        self.policy.optimizer = self.policy.optimizer_class(
            [{'params': actor, 'name': 'actor'}, {'params': critic, 'name': 'critic'}],
            lr=initial_lr, **self.policy.optimizer_kwargs)

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        progress = 1. - self._current_progress_remaining
        factor = min(1., max(0., (1. - progress) / .25))
        actor_lr = self.lr_schedule(self._current_progress_remaining) * factor
        optimizers.param_groups[0]['lr'] = actor_lr
        self.logger.record('train/actor_learning_rate', actor_lr)
        self.logger.record('train/critic_learning_rate', optimizers.param_groups[1]['lr'])


'''
replace_once("def run(args):", TAIL_PPO + "def run(args):")
replace_once("    model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0,",
             "    model = TailStablePPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0,")
replace_once("        self.model.ent_coef = (self.ent_coef_start\n                               + fraction*(self.ent_coef_end-self.ent_coef_start))",
             "        baseline_entropy = (self.ent_coef_start\n                            + fraction*(self.ent_coef_end-self.ent_coef_start))\n"
             "        tail_factor = min(1., max(0., (1. - progress) / .25))\n"
             "        self.model.ent_coef = baseline_entropy * tail_factor")
replace_once("entropy_schedule=dict(start=args.ent_coef,end=ent_coef_end,",
             "entropy_schedule=dict(start=args.ent_coef,end=0.,base_end=ent_coef_end,tail_start=.75,")
replace_once("learning_rate_schedule=dict(start=args.learning_rate,",
             "learning_rate_schedule=dict(actor_tail_start=.75,actor_end=0.,critic_unchanged=True,start=args.learning_rate,")
compile(SOURCE, "stage1_14x14_tail_actor.py", "exec")

records = []
for seed, owner, gpu in ((4, "chevin77", False), (6, "moochy", False), (9, "chevin77", False)):
    slug = f"s1-14x14-final7-ent003-np-tailactor-s{seed}-40m"
    folder = ROOT / "kaggle" / slug
    folder.mkdir(parents=True, exist_ok=False)
    args = list(BASE_ARGS)
    for option, value in (("--seed", str(seed)), ("--run-name", slug),
                          ("--output-root", "/kaggle/working/stage1_14x14_tail_actor")):
        args[args.index(option) + 1] = value
    code = "import subprocess,sys\nfrom pathlib import Path\n"
    code += ("subprocess.run([sys.executable,'-m','pip','install','-q',"
             "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n")
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(CONFIG)) + ")\n"
    code += "Path('/kaggle/working/train.py').write_text(" + repr(SOURCE) + ")\n"
    code += ("subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+"
             + repr(args) + ",check=True)\n")
    notebook = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": code.splitlines(True)}],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    metadata = {"id": f"{owner}/{slug}", "title": slug, "code_file": "run.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (folder / "train.py").write_text(SOURCE, encoding="utf-8")
    for name, value in (("run.ipynb", notebook), ("task.json", CONFIG),
                        ("launch_args.json", args), ("kernel-metadata.json", metadata)):
        (folder / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    records.append({"id": metadata["id"], "seed": seed, "variant": "tail_actor_entropy",
                    "timesteps": 40000000, "horizon": 2000, "gamma": .995,
                    "gae_lambda": .995, "move_cost": .005, "stay_cost": 0.,
                    "actor_tail_start": .75, "entropy_tail_start": .75,
                    "source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
                    "status": "prepared"})

report = ROOT / "reports/stage1_14x14_argmax_convergence"
report.mkdir(parents=True, exist_ok=True)
(report / "tail_actor_batch.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print(f"Prepared {len(records)} tail-stabilization runs")
