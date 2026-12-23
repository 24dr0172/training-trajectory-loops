"""Build CPU records after training. Verify all archived window distances from FP32 weights."""
from windows import *
import shutil
from scipy.spatial.distance import pdist
def extract(folder,seed):
    src=folder/'runs'/f'cos90_{seed}'
    assert (src/'trained.json').is_file()
    target=HERE/'records'/str(seed)
    target.mkdir(exist_ok=True,parents=True)
    for name in ['epochs.json','start.json','trained.json']:shutil.copyfile(src/name,target/name)
    matched(seed)
    tri=[]
    log=json.loads((target/'epochs.json').read_text())
    ends=[]
    errors=[]
    for ep in range(1,201):
        with np.load(src/f'epoch{ep:03d}.npz') as f:
            W=f['weights']
            assert np.isfinite(W).all() and W.shape[1]==DIM
            assert abs(float(f['losses'].mean())-log[ep-1]['training_loss'])<1e-5
            if ep in EPOCHS:
                assert np.array_equal(f['steps'],np.arange(99))
                assert np.array_equal(ends[-1],W[0])
                D=f['distances']
                assert D.shape==(99,99)
                # Independent CPU recomputation using centred coordinates.
                Z=W.astype(float)-W[0].astype(float)
                K=Z@Z.T
                V=K.diagonal()
                R=np.sqrt(np.maximum(0,V[:,None]+V[None,:]-2*K))
                np.fill_diagonal(R,0.)
                np.testing.assert_allclose(D,R,rtol=1e-8,atol=1e-10)
                np.testing.assert_allclose(D.diagonal(1),np.linalg.norm(np.diff(Z,axis=0),axis=1),rtol=1e-8,atol=1e-10)
                errors.append(float(abs(D-R).max()))
                tri.append(squareform(D))
            ends.append(W[-1].copy())
    np.savez_compressed(target/'windows.npz',epochs=EPOCHS,distances=tri)
    np.save(target/'final.npy',ends[-1])
    # Epoch ends retained to audit whole-run comparisons separately.
    Y=np.asarray(ends,dtype=float)
    Y-=Y[0].copy()
    K=Y@Y.T
    v=K.diagonal()
    D=np.sqrt(np.maximum(0,v[:,None]+v[None,:]-2*K))
    np.fill_diagonal(D,0.)
    np.save(target/'ends.npy',squareform(D))
    print(seed,matched(seed),max(errors),flush=True)
if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    for seed in (list(map(int,sys.argv[2:])) or range(221401,221406)):extract(folder,seed)
