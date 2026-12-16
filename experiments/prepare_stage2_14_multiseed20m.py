"""Ten 14x14 dynamic seeds at a common 20m transition budget."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
base=ROOT/'kaggle/s2-14x14-final7-ent003-s0-40m'
source=(base/'train.py').read_text(encoding='utf-8')
cfg=json.loads((base/'task.json').read_text(encoding='utf-8'))
base_args=json.loads((base/'launch_args.json').read_text(encoding='utf-8'))
records=[]
for seed in range(10):
    owner='chevin77' if seed<5 else 'moochy'
    slug=f's2-14x14-final7-ent003-s{seed}-20m'
    folder=ROOT/'kaggle'/slug
    folder.mkdir(parents=True,exist_ok=True)
    args=list(base_args)
    for key,value in (('--seed',str(seed)),('--timesteps','20000000'),('--run-name',slug),
                      ('--output-root','/kaggle/working/stage2_14x14_10seed20m')):
        args[args.index(key)+1]=value
    code='import subprocess,sys\nfrom pathlib import Path\n'
    code += "subprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
    code += "Path('/kaggle/working/task.json').write_text("+repr(json.dumps(cfg))+")\n"
    code += "Path('/kaggle/working/train.py').write_text("+repr(source)+")\n"
    code += "subprocess.run([sys.executable,'-u','/kaggle/working/train.py']+"+repr(args)+",check=True)\n"
    nb={'cells':[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                  'source':code.splitlines(True)}],
        'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
        'nbformat':4,'nbformat_minor':5}
    meta={'id':f'{owner}/{slug}','title':slug,'code_file':'run.ipynb',
          'language':'python','kernel_type':'notebook','is_private':True,
          'enable_gpu':False,'enable_tpu':False,'enable_internet':True,
          'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    for name,obj in [('run.ipynb',nb),('task.json',cfg),('train.py',source),
                     ('launch_args.json',args),('kernel-metadata.json',meta)]:
        (folder/name).write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2),encoding='utf-8')
    records.append({'id':meta['id'],'seed':seed,'timesteps':20000000,
                    'horizon':2000,'entropy_start':.03,'entropy_end':.003,
                    'stage':'dynamic_14x14','status':'prepared'})
report=ROOT/'reports/stage2_14_10seed20m'
report.mkdir(parents=True,exist_ok=True)
(report/'batch.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('Prepared',len(records),'runs')
