"""Resolve FP32 lane count from the actual CPU implementation, D=128 only."""
import torch,json,sys
from pathlib import Path
torch.set_num_threads(1)
def corpus():
    rng=torch.Generator().manual_seed(47009)
    x=torch.randn((16384,128),generator=rng)
    u=torch.randint(-24,25,x.shape,generator=rng)
    x[:8192]=torch.ldexp(x[:8192],u[:8192])
    x[8192:9216]=2**-13
    x[8192+torch.arange(1024),torch.arange(1024)%128]=1
    x[9216:10240]=torch.ldexp(x[9216:10240],u[9216:10240]-51)
    x[10240:11264]=torch.ldexp(x[10240:11264],u[10240:11264]+36)
    return x.bfloat16().float().square()
def reference(x):
    out=torch.empty(x.shape[0],1,dtype=torch.float32)
    torch.sum(x,-1,keepdim=True,dtype=torch.float32,out=out)
    return out
def model(x,v):
    view=x.view(x.shape[0],32//v,4,v)
    partial=torch.zeros_like(view[:,0])
    for t in range(view.shape[1]):partial+=view[:,t]
    lanes=partial[:,0]
    for g in (1,2,3):lanes+=partial[:,g]
    total=torch.zeros_like(lanes[:,0:1])
    for i in range(v):total+=lanes[:,i:i+1]
    return total
def select():
    x=corpus();ref=reference(x)
    diff={v:int((ref.view(torch.int32)!=model(x,v).view(torch.int32)).sum())for v in (4,8,16)}
    print(json.dumps(dict(rows=len(x),mismatched=diff,torch=torch.__version__)),flush=True)
    candidates=[v for v in diff if diff[v]==0]
    assert len(candidates)==1,'CPU sum tree unsupported, do not activate'
    return candidates[0]
if __name__=='__main__':
    v=select()
    Path(sys.argv[1],'tree.inc').write_text(f'constexpr int width={v};\nconstexpr const char* version={json.dumps(str(torch.__version__))};\n')
