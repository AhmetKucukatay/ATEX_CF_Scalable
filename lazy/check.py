"""Compare two completed measure.py folders. Exit 1 on any record discrepancy."""
import json,sys
from pathlib import Path
def read(p): return json.loads(p.read_text(encoding='utf8'))
def compare(a,b):
    x,y=[read(d/'config.json') for d in (a,b)]
    if (x.pop('lazy'),y.pop('lazy'))!=(0,1) or x!=y:
        raise ValueError('Expected matching eager and lazy configurations')
    u,v=[read(d/'audit.json') for d in (a,b)]
    changed=[n for n in set(u)|set(v) if u.get(n)!=v.get(n)]
    print('Changed warmup masks or layouts',len(changed),changed[:10])
    for k in ('dataset','candidates','seed','budget','pruning','threads','targets','model'):
        if x[k]!=y[k]: raise ValueError('Workloads differ in '+k)
    for k in ('device','version','batch','shrink','torch','gpu','reps'):
        if x[k]!=y[k]: print(k,x[k],'->',y[k])
    l,r=[read(d/'medians.json') for d in (a,b)]
    for k in ('wall_s','setup_s','candidate_s','candidate_calls','fallback_targets','successes','optimise_s','finish_s','other_s','targets_s','peak_allocated_MiB'):
        print(f'{k:20} {l[k]:10.4f} -> {r[k]:10.4f}')
    for k in ('wall_s','optimise_s'):
        print(f'{k} speedup {l[k]/r[k]:.3f}x')
    def records(p):
        rows=read(p)
        by={t['target_node']:t for t in rows}
        if len(rows)!=len(by) or set(by)!=set(x['targets']): raise ValueError(f'Invalid target set in {p}')
        return by
    ref=records(a/'run1.json')
    bad=bool(changed)
    for d,c in ((a,x),(b,y)):
        for i in range(1,c['reps']+1):
            p=d/f'run{i}.json'
            new=records(p)
            diff={n:[k for k in ref[n] if ref[n][k]!=new[n][k]] for n in ref if new[n]!=ref[n]}
            bad |= bool(diff)
            print(p,len(diff),'changed targets',list(diff.items())[:5])
    if bad: print('Investigate differences before claiming equivalence.')
    return int(bad)
if __name__=='__main__': sys.exit(compare(*map(Path,sys.argv[1:])))
