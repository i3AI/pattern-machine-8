from pathlib import Path
import numpy as np,json,base64,zlib,hashlib
BASE=Path(__file__).resolve().parent
def freeze():
    sibling=BASE.parents[2]/'pattern-machine-7'/'experiments'
    a,b=[(sibling/f).read_bytes() for f in ('618/corpus.txt','581/digits.txt')]
    pix=np.frombuffer(zlib.decompress(base64.b85decode(json.loads(b)['pixels'])),np.uint8).reshape(12,3072,196)
    ink=np.stack([p[np.random.default_rng([89,88900+k]).permutation(len(p))].reshape(-1,8)[:16384] for k,p in enumerate(pix)])
    raw=np.frombuffer(a[:196608],np.uint8).reshape(12,-1)
    np.savez_compressed(BASE/'source.npz',text=raw,ink=ink,source_sha=[hashlib.sha256(d).hexdigest() for d in (a,b)])
if __name__=='__main__':freeze()
