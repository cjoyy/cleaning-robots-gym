"""Prepare paired 14x14 Stage 1 Kaggle runs from final_runs/latest 7x7."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'logs/final_runs/latest/static_7x7/seed_0'
manifest = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
source = (BASE / 'source_snapshot.py').read_text(encoding='utf-8')
source = source.replace('not in (3,4,7)', 'not in (3,4,7,14)')
source = source.replace('choices=[3,4,7]', 'choices=[3,4,7,14]')
old_obstacles = '''        self.obstacles = (set() if c.grid_size==3 else
                          {(2,3),(3,2)} if c.grid_size==4 else
                          {(2,4),(3,6),(4,2),(5,5),(6,3)})'''
new_obstacles = '''        self.obstacles = (set() if c.grid_size==3 else
                          {(2,3),(3,2)} if c.grid_size==4 else
                          {(2,4),(3,6),(4,2),(5,5),(6,3)} if c.grid_size==7 else
                          {(2*r+dr-1,2*col+dc-1)
                           for r,col in ((2,4),(3,6),(4,2),(5,5),(6,3))
                           for dr in (0,1) for dc in (0,1)})'''
if old_obstacles not in source:
    raise RuntimeError('Baseline obstacle definition changed')
source = source.replace(old_obstacles, new_obstacles)
compile(source, 'stage1_14x14.py', 'exec')
cfg = dict(manifest['config'])
cfg.update(grid_size=14, max_steps=2000,
           move_energy=[.25,.25], clean_energy=[.5,.5], stay_energy=[.025,.025])
records = []
for label, end_entropy, owner in [('ent003', .003, 'chevin77'),
                                  ('ent005', .005, 'moochy')]:
    slug = f's1-14x14-final7-{label}-s0-40m'
    folder = ROOT / 'kaggle' / slug
    folder.mkdir(parents=True, exist_ok=True)
    args = ['--config','/kaggle/working/task.json','--grid','14','--horizon','2000',
            '--timesteps','40000000','--seed','0','--map-seed','2026',
            '--n-envs','8','--threads','1','--gae-lambda','.995',
            '--reward-scale','.01','--eval-freq','200000','--mean-window','100',
            '--learning-rate','.0001','--final-learning-rate','.000001',
            '--lr-decay-fraction','1','--ent-coef','.03',
            '--final-ent-coef',str(end_entropy),'--entropy-decay-fraction','1',
            '--stay-cost','0','--move-cost','.005','--blocked-move-penalty','0',
            '--away-charge-penalty','5','--reward-mode','remaining',
            '--alpha-global','20','--remaining-exponent','1',
            '--global-completion-bonus','0','--observation-mode','local',
            '--stagnation-beta','0','--stagnation-cap','50',
            '--run-name',slug,'--output-root','/kaggle/working/stage1_14x14_final7']
    code = "import subprocess,sys\nfrom pathlib import Path\n"
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text(" + repr(json.dumps(cfg)) + ")\n"
    code += "Path('/kaggle/working/train.py').write_text(" + repr(source) + ")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+" + repr(args) + ",check=True)\n"
    nb = {'cells':[{'cell_type':'code','metadata':{},'execution_count':None,
                    'outputs':[],'source':code.splitlines(True)}],
          'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
          'nbformat':4,'nbformat_minor':5}
    meta = {'id':f'{owner}/{slug}','title':slug,'code_file':'run.ipynb',
            'language':'python','kernel_type':'notebook','is_private':True,
            'enable_gpu':False,'enable_tpu':False,'enable_internet':True,
            'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('train.py',source),
                     ('launch_args.json',args),('kernel-metadata.json',meta)]:
        (folder/name).write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2),encoding='utf-8')
    records.append({'id':meta['id'],'source':'final_runs/latest/static_7x7/seed_0',
                    'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
                    'grid':14,'seed':0,'horizon':2000,'timesteps':40000000,
                    'move_energy':.25,'clean_energy':.5,'stay_energy':.025,
                    'entropy_start':.03,'entropy_end':end_entropy,
                    'map_seed':2026,'obstacle_rule':'2x2 expansion of each 7x7 obstacle',
                    'status':'prepared'})
report = ROOT/'reports/stage1_14x14_final7'
report.mkdir(parents=True,exist_ok=True)
(report/'batch.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records,indent=2))
