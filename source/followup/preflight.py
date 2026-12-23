from train import *
import shutil

if __name__=='__main__':
    assert __debug__
    root=ROOT/'preflight'/datetime.now().strftime('%Y%m%d-%H%M%S')
    root.mkdir(parents=True,exist_ok=False)
    assert shutil.disk_usage(ROOT).free>60*10**9
    ds=inputs()
    for arm in ['plain','m99','m90','resnet']:
        folder=root/arm
        train(arm,919101,ds,folder,trial=True)
        assert (folder/'trained.json').exists()
        with np.load(folder/'epoch001.npz') as z:
            assert z['weights'].shape[0]==(99 if arm=='plain' else 1)
            if arm=='plain':
                d=z['distances']
                assert d.shape==(99,99)
                np.testing.assert_allclose(d[9,12],np.linalg.norm(z['weights'][9].astype(float)-z['weights'][12]),rtol=1e-7)
    a,b=[json.loads((root/arm/'epochs.json').read_text())[0] for arm in ('m99','m90')]
    assert a['augmentation']==b['augmentation'] and a['order']==b['order']
    np.testing.assert_array_equal(np.load(root/'m99/initial.npy'),np.load(root/'m90/initial.npy'))
    save(root/'success.json',dict(path=str(root),time=stamp()))
    report('GPU preflight passed')
