"""Package two matched 80M PPO continuations per parent for private Kaggle runs."""

import base64
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = root / 'kaggle/s1-14x14-final7-ent003-np-s0-40m'
source = (root / 'continue_stage1_14x14_rank.py').read_text(encoding='utf-8')
runner = (base / 'train.py').read_text(encoding='utf-8')
config = (base / 'task.json').read_text(encoding='utf-8')
logs = root / 'logs'
parents = [
    (6, 'moochy', logs / 'local/stage1_14x14_rank/seed6/rank/last_model.zip', None, (2, 0)),
    (9, 'chevin77', next((logs / 'kaggle/stage1_14x14_discount_3seed/gamma999/seed9')
                         .rglob('checkpoint_20000768.zip')),
     'chevin77/s1-14x14-final7-ent003-np-gamma999-s9-40m', (0, 0)),
]

records = []
for seed, owner, parent, kernel, expected in parents:
    checksum = hashlib.sha256(parent.read_bytes()).hexdigest()
    for lr, label in [('1e-5', 'lr1em5'), ('3e-6', 'lr3em6')]:
        slug = f's1-14x14-long80m-s{seed}-{label}'
        folder = root / 'kaggle' / slug
        folder.mkdir(parents=True, exist_ok=True)
        code = (
            "import base64,hashlib,subprocess,sys\nfrom pathlib import Path\n"
            "work=Path('/kaggle/working')\n"
            "subprocess.run([sys.executable,'-m','pip','install','-q',"
            "'stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
        )
        for name, content in [('train.py', runner), ('continue.py', source), ('task.json', config)]:
            code += f"(work/{name!r}).write_text({content!r},encoding='utf-8')\n"
        if kernel:
            code += f"parents=list(Path('/kaggle/input').rglob({parent.name!r}))\n"
            code += "assert len(parents)==1,parents\nparent=parents[0]\n"
        else:
            payload = base64.b64encode(parent.read_bytes()).decode('ascii')
            code += "parent=work/'parent.zip'\n"
            code += f"parent.write_bytes(base64.b64decode({payload!r}))\n"
        code += f"assert hashlib.sha256(parent.read_bytes()).hexdigest()=={checksum!r}\n"
        flags = ['--seed', str(seed), '--rank-coef', '0', '--steps', '80000000',
                 '--learning-rate', lr, '--eval-every', '1000000',
                 '--checkpoint-every', '5000000', '--expected', *map(str, expected)]
        code += (
            "subprocess.run([sys.executable,'-u',str(work/'continue.py'),"
            "'--parent',str(parent),'--config',str(work/'task.json'),"
            f"'--output',str(work/{slug!r})]+{flags!r},check=True)\n"
        )
        compile(code, slug, 'exec')
        notebook = dict(cells=[dict(id='training', cell_type='code', metadata={},
                                    execution_count=None, outputs=[], source=code.splitlines(True))],
                        metadata=dict(kernelspec=dict(display_name='Python 3', language='python',
                                                      name='python3')), nbformat=4, nbformat_minor=5)
        metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb',
                        language='python', kernel_type='notebook', is_private=True,
                        enable_gpu=False, enable_tpu=False, enable_internet=True,
                        dataset_sources=[], competition_sources=[],
                        kernel_sources=[kernel] if kernel else [])
        for name, value in [('run.ipynb', notebook), ('kernel-metadata.json', metadata)]:
            (folder / name).write_text(json.dumps(value, indent=2), encoding='utf-8')
        records.append(dict(id=metadata['id'], seed=seed, parent_sha256=checksum,
                            parent=str(parent.relative_to(root)), learning_rate=float(lr),
                            timesteps=80000000, eval_every=1000000, checkpoint_every=5000000))

report = root / 'reports/stage1_14x14_argmax_convergence/long80m_batch.json'
report.write_text(json.dumps(records, indent=2), encoding='utf-8')
print(report)
