"""Exploratory simultaneous gradient games. Checkpoints include update zero."""
import numpy as np
from scipy.special import expit
from metrics import dist, bars, write, OUT

def network(p, x):
    w, b, v = p[:-1].reshape(3, 4)
    h = np.tanh(x[:, None]*w+b)
    q = (1-h*h)*v
    jac = np.column_stack((q*x[:, None], q, h, np.ones(len(x))))
    return h@v+p[-1], jac, q@w

def objective(p, x, z):
    fake, J, _ = network(p[:13], z)
    r, A, _ = network(p[13:], x)
    f, B, slope = network(p[13:], fake)
    value = -np.logaddexp(0, -r).mean()-np.logaddexp(0, f).mean()
    grad = np.r_[-J.T@(expit(f)*slope)/len(z),
                 A.T@expit(-r)/len(x)-B.T@expit(f)/len(z)]
    return value, grad

def gan(seed):
    rng = np.random.default_rng(seed)
    x = np.repeat([-.1,.1],128)+.02*rng.standard_normal(256)
    z = .1*rng.standard_normal(256)
    p = rng.normal(0,.3,26)
    yield p
    for _ in range(400):
        _, g = objective(p,x,z)
        p = p + .05*np.r_[-g[:13],g[13:]]
        yield p

def measure(path):
    D = dist(path)
    Z = bars(D)
    b,d = max(Z,key=lambda t:(1-t[0]/t[1],-t[0]),default=(0,0))
    R = np.maximum.accumulate(np.triu(D),axis=1)
    valid = R > 0
    if not valid.any():
        raise ValueError("No segment with a positive departure")
    R = 1-np.divide(D,R,out=np.full_like(D,np.inf),where=valid)
    i,k = np.unravel_index(R.argmax(),R.shape)
    j = i+D[i,i:k+1].argmax()
    return dict(count=len(Z),birth=b,death=d,bound=1-b/d if d else 0,
                start=i,peak=j,end=k,maximum=D[i,j],final=D[i,k],direct=R[i,k])


def verify(path, result):
    """Check via edge collapse and simplex reduction, then a scalar scan."""
    import gudhi
    D = dist(path)
    tree = gudhi.RipsComplex(distance_matrix=D).create_simplex_tree(max_dimension=1)
    tree.collapse_edges()
    tree.expansion(2)
    tree.persistence(homology_coeff_field=2, persistence_dim_max=True)
    z = tree.persistence_intervals_in_dimension(1)
    np.testing.assert_allclose(sorted(map(tuple,z)), sorted(map(tuple,bars(D))),
                               rtol=1e-10, atol=1e-12)
    best = -1
    for i in range(len(D)-1):
        peak = 0
        for k in range(i+1,len(D)):
            peak = max(peak,D[i,k])
            if peak and 1-D[i,k]/peak > best:
                best = 1-D[i,k]/peak
                pair = i,k
    assert pair == (result['start'],result['end'])
    assert best == result['direct'] and result['bound'] <= best+1e-12

if __name__=='__main__':
    out = OUT/'minmax'
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(42)
    p,x,z = (rng.normal(size=n) for n in (26,32,32))
    diff = [(objective(p+h,x,z)[0]-objective(p-h,x,z)[0])/2e-6
            for h in np.eye(26)*1e-6]
    np.testing.assert_allclose(diff,objective(p,x,z)[1],atol=1e-8,rtol=0)
    game = [(1.,0.)]
    for _ in range(126):
        a,b = game[-1]
        game.append((a-.05*b,b+.05*a))
    paths = {'bilinear':np.array(game)}
    paths.update({f'gan{s}':np.array(list(gan(s))) for s in range(5)})
    results = []
    for name,path in paths.items():
        row = measure(path)
        verify(path,row)
        results.append(dict(run=name,**row))
    np.savez_compressed(out/'checkpoints.npz',**paths)
    write(out/'results.csv',results)
    print('Checked both gradients and all six joint diagrams and direct maxima.')
