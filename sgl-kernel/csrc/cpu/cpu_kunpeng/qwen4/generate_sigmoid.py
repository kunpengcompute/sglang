"""Build device-specific, immutable activation tables from Torch CPU at package time.
No request data, trained weights, or model-dependent state enters this file.
"""
import torch,sys,json
from pathlib import Path
torch.set_num_threads(1)
out=Path(sys.argv[1]); assert out.is_dir()
bits=torch.arange(65536,dtype=torch.int32).short()
x=bits.view(torch.bfloat16)
assert x.isfinite().sum()==65280
a=x.sigmoid()
b=x.float().sigmoid()
def words(t):return t.view(torch.int16 if t.dtype==torch.bfloat16 else torch.int32)
def verify(source,expected,width):
    # Every finite BF16 pattern is checked at every supported size.
    n=source.numel()
    expanded=source.repeat(2)
    for k in range(1,129):
        count=k*width
        upper=(n+count-1)//count*count
        dst=torch.empty_like(expanded[:upper])
        for i in range(0,upper,count):
            torch.sigmoid(expanded[i:i+count].view(k,width),out=dst[i:i+count].view(k,width))
        if not torch.equal(words(dst[:n])[x.isfinite()],words(expected)[x.isfinite()]):
            print('Unsupported activation table',width,k,int((words(dst[:n])!=words(expected)).sum()))
            return False
    return True
bf_ok=verify(x,a,1)
fp_ok=verify(x.float(),b,128)
assert bf_ok,'Torch BF16 output depends on row count'
def emit(t,name,dt,mask):
    values=words(t).tolist()
    with (out/name).open('w')as f:
        f.write('alignas(64) static constexpr '+dt+' lut_'+dt+'[65536]={\n')
        for i in range(0,len(values),32):f.write(','.join(str(v&mask)+'u' for v in values[i:i+32])+',\n')
        f.write('};\n')
emit(a,'bf.inc','uint16_t',65535)
emit(b,'fp.inc','uint32_t',4294967295)
with (out/'fp.inc').open('a')as f:f.write('static constexpr bool fp_ok='+('true' if fp_ok else 'false')+';\n')
print(json.dumps(dict(torch=torch.__version__,bf_ok=bf_ok,fp_ok=fp_ok,rows=128,finite=65280)))
