"""Check the 205 PC1–PC2 windows of the unmatched plain SGD runs using coordinates relative to state 0, SVD and Ripser."""
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import squareform, pdist
from ripser import ripser
from metrics import DATA, OUT, rows


def leading(d):
    z = ripser(d/d.max(), distance_matrix=True, maxdim=1, coeff=2)["dgms"][1]*d.max()
    if not len(z):
        return 0., 0., 0.
    b,t = z[np.argmax(1-z[:,0]/z[:,1])]
    return b,t,1-b/t


def scan(d):
    r = np.zeros_like(d)
    for i in range(len(d)-1):
        peak = np.maximum.accumulate(d[i,i+1:])
        r[i,i+1:] = 1-d[i,i+1:]/peak
    return r


def main():
    sets = defaultdict(dict)
    for r in rows(OUT/"update_pairs.csv"):
        if r["plane"] == "PC12":
            sets[r["seed"],int(r["epoch"])][int(r["start"]),int(r["end"])] = r
    records = {(r["seed"],int(r["epoch"])): r for r in rows(OUT/"per_update.csv")
               if r["plane"] == "PC12"}
    present, short, both = [], [], []
    h_negative = 0
    assert len(records)==205
    for seed in sorted({key[0] for key in records}):
        with np.load(DATA/"windows"/(seed+".npz")) as file:
            epochs, triangles = file["epochs"], file["distances"]
        for epoch, triangle in zip(epochs,triangles,strict=True):
            key = (seed,int(epoch))
            row = records[key]
            d = squareform(triangle)
            z = d*d
            g = (z[0,:]+z[:,0,None]-z)/2
            w,v = np.linalg.eigh(g)
            x = v*np.sqrt(np.clip(w,0,None))
            np.testing.assert_allclose(squareform(pdist(x)), d, atol=1e-10, rtol=1e-8)
            u,s,_ = np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
            p = squareform(pdist(u[:,:2]*s[:2]))
            wd, pd = scan(d), scan(p)
            b,t,B = leading(p)
            np.testing.assert_allclose([100*B,100*wd.max(),100*pd.max(),100*leading(d)[2]],
                [float(row[k]) for k in ("B_pct","full_best_pct","projected_best_pct","full_B_pct")],
                atol=2e-5, rtol=1e-6)
            if B==0:
                assert row["eligible"]=="0" and not sets[key]
                continue
            present.append(key)
            # Match the single-precision endpoints to measured double-precision edges.
            b = p.flat[np.argmin(abs(p-b))]
            t = p.flat[np.argmin(abs(p-t))]
            ids = [(i,k) for i in range(len(p)-1) for k in range(i+1,len(p))
                   if p[i,k] <= b and max(p[i,i:k+1]) >= t]
            assert len(ids)==int(row["eligible"]) and set(ids)==set(sets[key])
            values = [[wd[i,k]*100,pd[i,k]*100] for i,k in ids]
            expected = [[float(sets[key][pair][col]) for col in ("full_pct","projected_pct")]
                        for pair in ids]
            np.testing.assert_allclose(values,expected,atol=1e-7,rtol=1e-8)
            M = max(wd[i,k] for i,k in ids)
            assert abs(100*M-float(row["full_on_best_pct"])) < 1e-7 and B < wd.max()
            h_negative += int(pd.max() < wd.max())
            if B > M+1e-6:
                short.append(key)
                if pd.max() < wd.max():
                    both.append(key)
    assert len(present)==175 and len(short)==14 and h_negative==8
    assert both==[("171304",e) for e in (60,67,68)]
    print("Independent Ripser and SVD check passed for 205 windows and all qualifying segments for the maximally persistent PC1-PC2 bars.")


if __name__ == "__main__":
    main()
