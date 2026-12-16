"""Warm-start 14x14 dynamic PPO from verified static last models."""

import base64
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
baseline = root / 'kaggle/s2-14x14-final7-ent003-s0-20m'
source = (baseline / 'train.py').read_text(encoding='utf-8')
config = (baseline / 'task.json').read_text(encoding='utf-8')
base_args = json.loads((baseline / 'launch_args.json').read_text())


def replace_once(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace_once('    cb = LearningCurveCallback(config,', """    import io
    import zipfile
    parent = Path(args.static_parent)
    with zipfile.ZipFile(parent) as archive:
        state = torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu', weights_only=True)
    model.policy.load_state_dict(state, strict=True)
    manifest['static_parent_sha256'] = hashlib.sha256(parent.read_bytes()).hexdigest()
    manifest['optimizer_initialization'] = 'fresh Adam'
    write_json(out/'manifest.json', manifest)
    cb = LearningCurveCallback(config,""")
replace_once('            self.evaluate()\n            self.next_eval',
             "            self.evaluate()\n            self.model.save(self.out/f'checkpoint_{self.num_timesteps:09d}')\n            self.next_eval")
replace_once("                                 depletions=metrics['mean_depletions']))",
             "                                 depletions=metrics['mean_depletions'],\n"
             "                                 depletion_free_success_rate=metrics['depletion_free_success_rate']))")
replace_once("    p.add_argument('--grid',", "    p.add_argument('--static-parent', default='/kaggle/working/static_parent.zip')\n    p.add_argument('--grid',")
compile(source, 'stage2_14x14_warm.py', 'exec')

report = root / 'reports/stage2_14x14_warm_pilot'
report.mkdir(parents=True, exist_ok=True)
results = json.loads((root / 'reports/stage1_14x14_entropy001_validation/results_verified.json').read_text())
rows = []
for seed in range(10):
    parent = next(r for r in results if r['grid'] == 14 and r['seed'] == seed)
    assert parent['verified']
    local = parent['id'] is None
    if local:
        owner = 'chevin77' if seed == 6 else 'moochy'
        path = next((root / 'logs/local/stage1_entropy_validation' / parent['slug']).rglob('last_model.zip'))
    else:
        owner, parent_slug = parent['id'].split('/')
        path = next((root / 'logs/kaggle/stage1_entropy_validation' / parent_slug).rglob('last_model.zip'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    slug = f's2-14x14-warm-ent001-lr3em6-s{seed}-20m'
    args = base_args.copy()
    for key, value in {'--seed': str(seed), '--run-name': slug, '--eval-freq': '1000000',
                       '--learning-rate': '3e-6', '--final-learning-rate': '3e-6',
                       '--ent-coef': '.001', '--final-ent-coef': '.001',
                       '--output-root': '/kaggle/working/stage2_14x14_warm'}.items():
        args[args.index(key) + 1] = value
    folder = root / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in [('train.py', source), ('task.json', config),
                       ('launch_args.json', json.dumps(args, indent=2))]:
        (folder / name).write_text(text, encoding='utf-8')
    rows.append(dict(id=f'{owner}/{slug}', slug=slug, seed=seed,
                     parent=parent['id'], parent_path=str(path.relative_to(root)),
                     parent_sha256=digest, parent_dirt=parent['final']['dirt'],
                     parent_depletions=parent['final']['depletions'],
                     timesteps=20000000, entropy=.001, learning_rate=3e-6,
                     eval_every=1000000, checkpoint_every=1000000,
                     validation_episodes=32, final_eval_episodes=100))
    code = (
        "import hashlib,shutil,subprocess,sys\nfrom pathlib import Path\n"
        "work=Path('/kaggle/working')\n"
        "subprocess.run([sys.executable,'-m','pip','install','-q',"
        "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    )
    for name, content in [('train.py', source), ('task.json', config)]:
        code += f"(work/{name!r}).write_text({content!r},encoding='utf-8')\n"
    if local:
        payload = base64.b64encode(path.read_bytes()).decode('ascii')
        code += f"import base64\n(work/'static_parent.zip').write_bytes(base64.b64decode({payload!r}))\n"
    else:
        code += (
            "parents=[p for p in Path('/kaggle/input').rglob('last_model.zip') "
            f"if {parent_slug!r} in p.parts]\n"
            "assert len(parents)==1,parents\n"
            "shutil.copyfile(parents[0],work/'static_parent.zip')\n"
        )
    code += (
        f"assert hashlib.sha256((work/'static_parent.zip').read_bytes()).hexdigest()=={digest!r}\n"
        f"subprocess.run([sys.executable,'-u',str(work/'train.py')]+{args!r},check=True)\n"
    )
    compile(code, slug, 'exec')
    notebook = dict(cells=[dict(id='training', cell_type='code', metadata={},
                                execution_count=None, outputs=[], source=code.splitlines(True))],
                    metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                  name='python3')), nbformat=4, nbformat_minor=5)
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                    language='python', kernel_type='notebook', is_private=True,
                    enable_gpu=seed == 6, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=[] if local else [parent['id']])
    for name, obj in [('run.ipynb', notebook), ('kernel-metadata.json', metadata)]:
        (folder / name).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
(report / 'batch.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
