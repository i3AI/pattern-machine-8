"""Build the registered numerical fixture from the local PM7 archive."""
from pathlib import Path
import numpy as np,hashlib,base64,zlib,json
BASE=Path(__file__).resolve().parent
ORIGINALS={
'618/corpus.txt':'9106d2df3dae28d7a2b133e39e639c81d135cd36d656e50f78ed6ed73a6652cd',
'434/code.txt':'c593269e86ae605829396dfc04be9aa2a99b4966efaa927956c6dff3e712e365',
'581/digits.txt':'08b9974245b4f340ce0c62d189e12dbf1d4053974c579b651dd03e7406588a60'}
def freeze():
    pm7=BASE.parents[2]/'pattern-machine-7'/'experiments'
    streams=[]
    for name,digest in ORIGINALS.items():
        raw=(pm7/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        if name.startswith('581'):
            pixels=np.frombuffer(zlib.decompress(base64.b85decode(json.loads(raw)['pixels'])),np.uint8).reshape(12,3072,196)
            ink=np.stack([p[np.random.default_rng([125,k]).permutation(len(p))].ravel()[:524288] for k,p in enumerate(pixels)]).reshape(12,16,32768)
        else:
            streams.append(np.frombuffer(raw[:12*32768],np.uint8).reshape(12,8,4096))
    prose,code=streams
    np.savez_compressed(BASE/'source.npz',prose=prose,code=code,ink=ink,hashes=list(ORIGINALS.values()))
    print(hashlib.sha256((BASE/'source.npz').read_bytes()).hexdigest())
if __name__=='__main__':freeze()
