"""Run in the Nebula repo root. Preview by default. --write copies verified report outputs only."""
from pathlib import Path
import argparse, csv, json, statistics, math, shutil, subprocess, sys

def require(ok,msg):
    if not ok: raise SystemExit(msg)
def read(p): return json.loads(p.read_text())
def git(*args): return subprocess.check_output(['git',*args],text=True).strip()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    require(not git('rev-parse','--show-prefix'),'Run from repository root')
    branch=git('branch','--show-current')
    print('Branch:',branch)
    if a.write:
        require(branch in ('gpu-batched-explainer','feature/gpu-batched-explainer'),'Switch to your GPU branch first.')
    dst=Path('results/gpu/cora/seed_104')
    if a.write: require(not dst.exists(),f'Already present: {dst}. No files changed.')
    root=Path('runs')
    cpu=root/'full_cpu'
    require((cpu/'config.json').is_file(),'Missing runs/full_cpu/config.json. Run in the Nebula checkout containing your original runs.')
    base=read(cpu/'config.json')
    require(base['dataset']=='cora' and base['seed']==104 and base['candidates']=='staged' and base['budget']==5 and base['pruning'] and len(set(base['targets']))==516 and base['threads']==1,'Unexpected CPU workload.')
    def matches(p,wall,batch,reps,dev='cuda',lazy=None):
        try:
            c=read(p/'config.json')
            return (all(c[k]==base[k] for k in ['model','targets','dataset','candidates','seed','budget','pruning','threads'])
                and c['device']==dev and c['batch']==batch and c['reps']==reps and c['shrink']==int(dev=='cpu')
                and (lazy is None or c['lazy']==lazy)
                and abs(read(p/'medians.json')['wall_s']-wall)<0.0051)
        except (OSError,KeyError,ValueError,TypeError): return False
    require(matches(cpu,69.8026,64,3,'cpu'),'CPU run differs from the report.')
    pairs=[p for p in root.glob('lazy_n0_*') if matches(p/'lazy',31.1032,516,5,lazy=1) and matches(p/'eager',40.2701,516,5,lazy=0)]
    require(len(pairs)==1,f'Expected one matching five-run pair. Found {pairs}. Check runs/lazy_n0_*/ directories.')
    pair=pairs[0]
    jobs={'full_cpu':cpu,'eager':pair/'eager','lazy':pair/'lazy'}
    missing=[]
    for batch,chunk,wall in [(32,256,97.68),(64,256,61.30),(128,256,57.69),(256,256,54.30),(256,516,38.74),(384,516,41.13),(516,516,37.61)]:
        label=f'b{batch}_c{chunk}'
        found=[p for p in root.glob('full_gpu*') if matches(p,wall,batch,3) and read(p/'config.json').get('chunk',chunk)==chunk]
        if len(found)==1: jobs[label]=found[0]
        else: missing.append(label)
    copies=[]
    ref=None
    walls={}
    table=[]
    for name,p in jobs.items():
        c=read(p/'config.json')
        with (p/'times.csv').open() as f: rows=list(csv.DictReader(f))
        w=statistics.median(float(r['wall_s']) for r in rows)
        require(len(rows)==c['reps'] and math.isclose(w,read(p/'medians.json')['wall_s']),f'Inconsistent times: {p}')
        walls[name]=w
        print(f'{p} -> {name} | {w:.4f} s | {len(rows)} runs')
        table.append(f'| [{name}]({name}/) | {p.name} | {len(rows)} | {w:.4f} |')
        files=['config.json','times.csv','medians.json']
        if name in ('eager','lazy'): files.append('audit.json')
        for i in range(1,c['reps']+1):
            files.extend([f'run{i}.json',f'stages{i}.json'])
            raw=read(p/f'run{i}.json')
            records={t['target_node']:t for t in raw}
            require(len(records)==len(raw)==516 and set(records)==set(base['targets']),f'Invalid target list: {p} run {i}')
            if name in ('full_cpu','eager','lazy'):
                if ref is None: ref=records
                require(sum(bool(v['success']) for v in records.values())==392,'Unexpected success count')
                if name=='full_cpu': require(records==ref,'CPU repetitions differ')
                else:
                    if name=='eager' and i==1: gpu=records
                    require(records==gpu,'GPU repetitions differ')
                    changes={n:sorted(k for k in ref[n].keys()|t.keys() if t.get(k)!=ref[n].get(k)) for n,t in records.items() if t!=ref[n]}
                    require(changes=={1142:['epochs']},f'Unexpected differences: {changes}')
        for file in files:
            src=p/file
            require(src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(root.resolve()),f'Missing or invalid file: {src}')
            copies.append((src,Path(name)/file))
    require(read(pair/'eager/audit.json')==read(pair/'lazy/audit.json'),'Audit mismatch')
    report=['# LF-ATEX on Nebula — Tables XV and XVI','',
        f"CPU batched / GPU lazy = {walls['full_cpu']:.4f} / {walls['lazy']:.4f} = **{walls['full_cpu']/walls['lazy']:.3f}×**.",
        f"GPU eager / GPU lazy = {walls['eager']:.4f} / {walls['lazy']:.4f} = **{walls['eager']/walls['lazy']:.3f}×**.",'',
        'All 516 explanations matched on Nebula. Only the epoch count for node 1142 differed between CPU and GPU. Each run had 392 successes. Eager and lazy GPU records matched.','',
        '| Results | Source folder | Runs | Median wall (s) |','|---|---|---:|---:|',*table,'',
        'Sweep labels b and c denote the batch and chunk limits from Table XV. The eager/lazy experiment was run separately.']
    if missing:
        msg='Sweep rows with no unique match, excluded: '+', '.join(missing)
        print(msg);report.extend(['',msg])
    if (pair/'comparison.txt').is_file() and not (pair/'comparison.txt').is_symlink():
        copies.append((pair/'comparison.txt',Path('comparison.txt')))
    if not a.write:
        print('Preview only. Use --write to collect these results.')
        return
    dst.mkdir(parents=True,exist_ok=False)
    for src,rel in copies:
        (dst/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst/rel)
    (dst/'README.md').write_text('\n'.join(report)+'\n')
    print(f'Copied {len(copies)} files and wrote {dst}/README.md. Git index unchanged.')
if __name__=='__main__': main()
