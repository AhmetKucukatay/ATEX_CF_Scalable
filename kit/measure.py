"""From project root: python kit/measure.py --device cpu --out runs/cpu"""
import argparse, csv, hashlib, json, os, platform, statistics as st, sys, time
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--data',choices=['cora','BA-SHAPES'],default='cora')
    p.add_argument('--cand',choices=['attack','staged'],default='staged')
    p.add_argument('--nodes',type=int,default=50,help='0 = all')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--ratio',type=float,default=4.0)
    p.add_argument('--chunk',type=int,default=256)
    p.add_argument('--max-elems',type=int,default=8000000)
    p.add_argument('--shrink',type=int,choices=[0,1],default=1)
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.batch,a.reps)<1 or a.nodes<0: p.error('Invalid size or repetition count')
    root=Path.cwd()
    if not (root/'batched/harness.py').exists(): p.error('Run from the batched project root')
    if a.out.exists(): p.error('Use a fresh output directory')
    sys.path.insert(0,str(root))
    for k in list(os.environ):
        if k.startswith('ATEX_'): del os.environ[k]
    os.environ.update(ATEX_MODE='batched',ATEX_DATA=a.data,ATEX_CAND=a.cand,ATEX_SEED='104',
        ATEX_KAPPA='5',ATEX_PRUNING='1',ATEX_BATCH_DEVICE=a.device,ATEX_BATCH=str(a.batch),
        ATEX_BATCH_SHRINK=str(a.shrink),ATEX_SEQ_THREADS='1',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    os.environ["ATEX_BATCH_RATIO"] = str(a.ratio)
    os.environ["ATEX_BATCH_ELEMS"] = str(a.max_elems)
    os.environ["ATEX_BATCH_CHUNK"] = str(a.chunk)
    
    import torch
    from batched import engine,harness,runner
    torch.set_num_threads(1)
    gpu=a.device=='cuda'
    version=getattr(engine,'CUDA_PORT_VERSION',0)
    if gpu and (not version or not torch.cuda.is_available()):
        p.error('Apply 01-cuda.patch and check CUDA-enabled PyTorch and the GPU')
    if gpu:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    model=Path('model_save/GCN')/a.data/'2-layer/gcn_model.pth'
    stored=Path('batched/full_eval/models')/a.data/'seed104/gcn_model.pth'
    if not model.exists():
        if not stored.exists(): p.error('Missing archived seed104 checkpoint')
        model.parent.mkdir(parents=True,exist_ok=True)
        with model.open('xb') as f: f.write(stored.read_bytes())
        print('Installed',model)
    if stored.exists() and digest(stored)!=digest(model):
        p.error('Different live checkpoint. Use a fresh project copy to preserve it.')
    mod,state,targets=harness.load(a.data,a.nodes)
    if not targets or len(set(targets))!=len(targets): raise ValueError('Empty or duplicate targets')
    a.out.mkdir(parents=True)
    meta=dict(dataset=a.data,candidates=a.cand,seed=104,budget=5,pruning=True,threads=1,
              targets=targets,model=digest(model),device=a.device,batch=a.batch,shrink=a.shrink,
              version=version,torch=str(torch.__version__),cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name() if gpu else None,platform=platform.platform(),
              engine=digest(Path(engine.__file__)),reps=a.reps)
    meta["ratio"] = a.ratio
    meta["max_elems"] = a.max_elems
    meta["chunk"] = a.chunk
    
    save(a.out/'config.json',meta)
    rows=[]
    real=engine.explain_batch
    def timed(*args,**kwargs):
        nonlocal clock
        clock=kwargs['clock']
        return real(*args,**kwargs)
    engine.explain_batch=timed
    try:
        for i in range(a.reps+1):
            print('Warmup' if i==0 else f'Run {i}',flush=True)
            clock={}
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            res=runner.run_batched(mod,state,targets)
            if gpu: torch.cuda.synchronize()
            wall=time.perf_counter()-start
            if set(res)!=set(targets): raise ValueError('Missing or unexpected target')
            peak=torch.cuda.max_memory_allocated()/2**20 if gpu else 0
            if gpu and peak==0: raise RuntimeError('No CUDA allocations detected')
            if i==0: continue
            rec=[]
            for n in targets:
                r=res[n]
                d={k:r[k] for k in ('target_node','success','original_pred','new_pred','explanation_size')}
                for k in ('added_edges','removed_edges'):
                    d[k]=[[int(u),int(v)] for u,v in r[k]]
                d.update(epochs=r['profile_metrics']['epochs'],stage=r['profile_metrics']['stage'])
                rec.append(d)
            save(a.out/f'run{i}.json',rec)
            save(a.out/f'stages{i}.json',clock)
            row=dict(run=i,wall_s=wall,optimise_s=clock['optimise'],finish_s=clock['finish'],
                other_s=wall-clock['optimise']-clock['finish'],targets_s=len(targets)/wall,
                peak_allocated_MiB=peak,successes=sum(d['success'] for d in rec),
                needed=sum(b['target_steps'] for b in clock['batches']),
                computed=sum(b['computed_steps'] for b in clock['batches']))
            rows.append(row)
            with (a.out/'times.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(rows)
    finally:
        engine.explain_batch=real
    med={k:st.median(r[k] for r in rows) for k in rows[0] if k!='run'}
    save(a.out/'medians.json',med)
    print('Medians',med)
if __name__=='__main__': main()
