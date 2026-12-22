"""Standalone control-flow test for the patched project. Uses simulated tensor/model dependencies."""
import contextlib,io,os,random,sys,time,types
from pathlib import Path
from types import SimpleNamespace as Obj

def module(name,**attrs):
    m=sys.modules[name]=types.ModuleType(name)
    m.__dict__.update(attrs)
    if '.' in name:
        parent,k=name.rsplit('.',1)
        setattr(sys.modules[parent],k,m)
    return m

class Array:
    shape=(10,10)
    def __getitem__(self,k): return self
    def toarray(self): return self
    def max(self): return self
    def item(self): return 1
    def __add__(self,x): return self
    def argmax(self,dim): return self

a=Array()
rng=random.Random()
nr=random.Random()
np=module('numpy',random=Obj(seed=nr.seed,get_state=nr.getstate,set_state=nr.setstate),ix_=lambda *x:x)
torch=module('torch',manual_seed=rng.seed,get_rng_state=rng.getstate,set_rng_state=rng.setstate,
             zeros=lambda *x:0,get_num_threads=lambda:1,tensor=lambda *x,**kw:a,float=float)
module('scipy')
module('scipy.sparse',csr_matrix=object)
module('psutil',Process=lambda:Obj(memory_full_info=lambda:Obj(uss=1)))
module('config')
cfg=module('config.config',CAND_MODE='staged',PRUNING=True)
module('explainer')
module('explainer.ac_explanation')
class Explainer:
    def __init__(self,**kw):
        self.target=kw['target_node']
        self.stage=int(9 in kw['node_num_l_hop'][1])
        self.n=self.y_orig=self.y_pred_orig=self.extended_sub_adj=1
        self.m0=Obj(numel=lambda:1)
        self.mask=(rng.random(),nr.random())
    def explain(self): raise AssertionError('Unexpected sequential solver')
module('explainer.ac_explanation.ac_explainer',ACExplainer=Explainer)
module('batched')
engine=module('batched.engine',model_weights=lambda m:None,Setup=lambda e:e)
module('batched.candidates',FastCandidates=None)
runner=module('batched.runner')
exec(Path('batched/runner.py').read_text(),runner.__dict__)
runner.edit_lists=lambda *args:([],[])
main=module('mock_main',np=np,torch=torch,time=time,CAND_MODE='staged',ACExplainer=Explainer,
    OrbitAttack=lambda *args,**kw:object(),k_hop_subgraph=lambda **kw:(Obj(tolist=lambda:[kw['node_idx']]),0,0,0),
    two_hop_candidates=lambda *args:[8],k_hop_nodes=lambda *args:[])
source=Path('counterfactual_explanation_subgraph/ACExplainer_subgraph/acexplainer_subgraph.py').read_text()
# Only the setup portion is needed. Omit sequential reporting.
source=source[source.index('def generate_acexplainer_subgraph('):source.index('    t_explain = time.perf_counter()')]
for k in 'N_LOCAL_CAND LAMBDA_PRED LAMBDA_DIST LAMBDA_PLAU NUM_EPOCHS_AC OPTIMIZER_AC N_Momentum_AC LEARNING_RATE_AC MAX_EDITS C TAU_PLUS TAU_MINUS α1 α2 α3 α4 TAU_C'.split():
    setattr(main,k,1)
exec(source,main.__dict__)
state=dict.fromkeys('df_orbit gnn_model surrogate nhid dropout with_bias heads_num idx_test output_dir'.split())
state.update(seed=104,device='cpu',dataset_name='cora',test_model='GCN',attack_method='GOttack',
             data=Obj(adj=a,labels=a),pyg_data=Obj(edge_index=a,x=a),pre_output=a,gcn_layer=2,top_t=10)
os.environ.update(ATEX_DENSE_ONCE='0',ATEX_FASTCAND='0',ATEX_BATCH_LOCAL='0',ATEX_BATCH_CHUNK='3')
def run(lazy,fail):
    calls=[]
    masks={}
    def candidates(*args):
        calls.append(args[3])
        return [9]
    main.get_attack_nodes=candidates
    def solve(setups,*args,**kw):
        for s in setups: masks[s.target,s.stage]=s.mask
        return [dict(success=s.target not in fail or (s.stage and s.target%2),delta_A=0,new_pred=1,steps=2) for s in setups]
    engine.explain_batch=solve
    os.environ['ATEX_LAZY']=str(lazy)
    with contextlib.redirect_stdout(io.StringIO()):
        res=runner.run_batched(main,state,range(7))
    assert calls==sorted(fail if lazy else range(7)),calls
    assert main.get_attack_nodes is candidates
    assert {n for n,r in res.items() if r['profile_metrics']['stage']==1}==fail
    return masks,{n:r['success'] for n,r in res.items()}
for failed in (set(),{1,2,4,6},set(range(7))):
    assert run(0,failed)==run(1,failed)
print('Passed all-success, mixed and all-failure local stages across three chunks')
