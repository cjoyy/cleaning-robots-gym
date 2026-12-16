"""Prepare one 14x14 dynamic run and two matched 30x30 static runs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'logs/final_runs/latest'
OBSTACLES = ((2,4),(3,6),(4,2),(5,5),(6,3))

def scaled_obstacles(grid):
    # Tile each baseline obstacle into a square, preserving obstacle density.
    scale = {14:2,30:4,35:5}[grid]
    return {(scale*(r-1)+dr+1,scale*(c-1)+dc+1)
            for r,c in OBSTACLES for dr in range(scale) for dc in range(scale)}

def prepare(stage,grid,entropy,owner):
    group = 'static_7x7' if stage == 1 else 'dynamic_7x7'
    base = BASE/group/'seed_0'
    manifest = json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    source = (base/'source_snapshot.py').read_text(encoding='utf-8')
    if stage == 1:
        source = source.replace('not in (3,4,7)',f'not in (3,4,7,{grid})')
        source = source.replace('choices=[3,4,7]',f'choices=[3,4,7,{grid}]')
        old = '''        self.obstacles = (set() if c.grid_size==3 else
                          {(2,3),(3,2)} if c.grid_size==4 else
                          {(2,4),(3,6),(4,2),(5,5),(6,3)})'''
    else:
        source = source.replace('not in (4,7)',f'not in (4,7,{grid})')
        source = source.replace('choices=[4,7]',f'choices=[4,7,{grid}]')
        old = '        self.obstacles = {(2,3),(3,2)} if c.grid_size==4 else {(2,4),(3,6),(4,2),(5,5),(6,3)}'
    if old not in source:
        raise RuntimeError(f'Source obstacle contract changed for stage {stage}')
    new = ('        self.obstacles = {(2,3),(3,2)} if c.grid_size==4 else '
           '{(2,4),(3,6),(4,2),(5,5),(6,3)} if c.grid_size==7 else '
           +repr(scaled_obstacles(grid)))
    source = source.replace(old,new)
    compile(source,f'stage{stage}_{grid}.py','exec')
    cfg = dict(manifest['config'])
    scale = (7/grid)**2
    horizon = {14:2000,30:9000,35:12500}[grid]
    cfg.update(grid_size=grid,max_steps=horizon)
    for key in ('move_energy','clean_energy','stay_energy'):
        cfg[key] = [round(v*scale,8) for v in cfg[key]]
    suffix = 'ent003' if entropy == .003 else 'ent005'
    slug = f's{stage}-{grid}x{grid}-final7-{suffix}-s0-40m'
    folder = ROOT/'kaggle'/slug
    folder.mkdir(parents=True,exist_ok=True)
    args = ['--config','/kaggle/working/task.json','--grid',str(grid),
            '--horizon',str(horizon),'--timesteps','40000000','--seed','0',
            '--map-seed','2026','--n-envs','8','--threads','1',
            '--eval-freq','200000' if grid==14 else '500000',
            '--mean-window','100','--learning-rate','.0001',
            '--final-learning-rate','.000001','--lr-decay-fraction','1',
            '--ent-coef','.03','--final-ent-coef',str(entropy),
            '--entropy-decay-fraction','1','--stay-cost','0',
            '--blocked-move-penalty','0','--reward-mode','remaining',
            '--run-name',slug,'--output-root',f'/kaggle/working/stage{stage}_{grid}x{grid}_final7']
    if stage == 1:
        args += ['--gae-lambda','.995','--reward-scale','.01',
                 '--move-cost','.005','--away-charge-penalty','5',
                 '--alpha-global','20','--remaining-exponent','1',
                 '--global-completion-bonus','0','--observation-mode','local',
                 '--stagnation-beta','0','--stagnation-cap','50']
    else:
        args += ['--move-success','.9','--spawn-probability','.01',
                 '--dirt-increment-max','.05','--dynamics-level','energy-mild',
                 '--validation-episodes','32','--eval-episodes','100',
                 '--away-charge-penalty','5']
    code = 'import subprocess,sys\nfrom pathlib import Path\n'
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text("+repr(json.dumps(cfg))+")\n"
    code += "Path('/kaggle/working/train.py').write_text("+repr(source)+")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+"+repr(args)+",check=True)\n"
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
    return {'id':meta['id'],'stage':stage,'grid':grid,'seed':0,'horizon':horizon,
            'timesteps':40000000,'entropy_start':.03,'entropy_end':entropy,
            'battery_costs':{k:cfg[k] for k in ('move_energy','clean_energy','stay_energy')},
            'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'source_manifest':str(base/'manifest.json'),'status':'prepared'}

jobs=[prepare(2,14,.003,'chevin77'),
      prepare(1,30,.003,'chevin77'),prepare(1,30,.005,'moochy'),
      prepare(1,35,.003,'chevin77')]
report=ROOT/'reports/stage2_14_stage1_30'
report.mkdir(parents=True,exist_ok=True)
(report/'batch.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
print(json.dumps(jobs,indent=2))
