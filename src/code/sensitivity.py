"""Sampling, simultaneous matching, scale and endpoint checks on saved trajectories."""
import argparse
import math
from statistics import median
from metrics import PROJECT as root, OUT
import numpy as np
from ripser import ripser
from check_intervals import cohort, transforms, intervals, EPS
from metrics import bars, dist, rows, write


def leading(matrix):
    diagram = bars(matrix)
    b, d = max(diagram, key=lambda z: (1-z[0]/z[1], -z[0]), default=(0., 0.))
    bound = 1-b/d if d else 0.
    step = np.diagonal(matrix, 1).max()
    return b, d, bound, step, len(diagram)


def crosscheck(matrix, bound):
    z = ripser(matrix, distance_matrix=True, maxdim=1, coeff=2)["dgms"][1]
    other = max((1-float(b)/float(d) for b,d in z if d>b), default=0.)
    assert abs(other-bound)<EPS, (bound,other)


def match_segments(matrix, seed):
    """Assign each bar in each GAN run a distinct qualifying segment using unadjusted birth and death values."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    diagram = sorted(map(tuple,bars(matrix)))
    peak = intervals(matrix)[0]
    i, k = np.triu_indices(len(matrix), 1)
    ends, peaks = matrix[i,k], peak[i,k]
    graph = csr_matrix(np.array([(ends<=b) & (peaks>=d) for b,d in diagram]))
    pairs = maximum_bipartite_matching(graph, perm_type="column")
    assert len(pairs) == len(set(pairs)) == len(diagram) and min(pairs) >= 0
    for index, ((b,d), col) in enumerate(zip(diagram, pairs, strict=True)):
        assert ends[col] <= b < d <= peaks[col]
        yield dict(seed=seed, bar_index=index, birth=b, death=d, bound=1-b/d,
                   start=i[col],end=k[col],final=ends[col],peak=peaks[col],
                   drawdown=1-ends[col]/peaks[col])


def games():
    ref = {r["run"]: r for r in rows(root/"minmax"/"results.csv")}
    projected = {r["run"]: r for r in rows(root/"minmax"/"projection.csv")}
    with np.load(root/"minmax"/"checkpoints.npz") as paths:
        for seed in range(5):
            name = f"gan{seed}"
            centered = paths[name] - paths[name].mean(axis=0)
            fixed = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
            # Both ends are kept. The group of 26 parameters retains its original scale.
            for stride in (1, 2, 5, 10, 20, 40):
                x = paths[name][::stride]
                assert len(x) == 400//stride + 1
                joint = dist(x)
                b, d, bound, step, count = leading(joint)
                score = intervals(joint)[1]
                i, k = np.unravel_index(score.argmax(), score.shape)
                y = x-x.mean(axis=0)
                plane = dist(y @ np.linalg.svd(y, full_matrices=False)[2][:2].T)
                _, _, pb, _, _ = leading(plane)
                frozen = dist(fixed[::stride])
                frozen_b = pb if stride == 1 else leading(frozen)[2]
                crosscheck(joint,bound)
                crosscheck(plane,pb)
                crosscheck(frozen,frozen_b)
                plane_max = intervals(plane)[1].max()
                assert plane_max >= pb-1e-12
                if stride == 1:
                    np.testing.assert_allclose([bound, score.max(), pb],
                        [float(ref[name]["bound"]), float(ref[name]["direct"]),
                         float(projected[name]["bound"])], atol=1e-10, rtol=0)
                assert bound <= score.max()+1e-12
                yield dict(seed=seed, stride=stride, checkpoints=len(x), joint_bars=count,
                           birth=b, death=d, largest_step=step, joint_B=bound,
                           joint_R=score.max(), start=i*stride, end=k*stride, plane_B=pb,
                           G_pp=100*(pb-score.max()), plane_R=plane_max,
                           H_pp=100*(plane_max-score.max()), fixed_plane_B=frozen_b,
                           fixed_G_pp=100*(frozen_b-score.max()))


def classifiers():
    ref = {(r["name"], r["method"]): r for r in rows(root/"tables"/"intervals.csv")}
    for name, weights in cohort():
        original = intervals(weights)[1]
        for method, m in transforms(weights):
            for label,view in [(method,m)]:
                view = view/view.max()
                b, d, bound, step, count = leading(view)
                if bound <= EPS:
                    # Do not use sub-tolerance numerical residues to select endpoints.
                    b = d = 0.
                if label == method:
                    stored = ref[name, label]
                    np.testing.assert_allclose([bound,original.max()],
                        [float(stored["B"]),float(stored["best_full"])],atol=EPS,rtol=0)
                result = dict(name=name, method=label, B=bound, weight_R=original.max(),
                              G_pp=100*(bound-original.max()), birth=b, death=d,
                              largest_step=step, eligible="", relaxed="",
                              best_weight_eligible="", best_weight_relaxed="")
                if bound > EPS:
                    peak = intervals(view)[0]
                    for slack, key in [(0., "eligible"), (.01*(d-b), "relaxed")]:
                        mask = np.triu((view<=b+slack) & (peak>=d-slack),1)
                        assert mask.any()
                        result[key] = int(mask.sum())
                        result["best_weight_"+key] = original[mask].max()
                    if label == method:
                        assert result["eligible"] == int(stored["eligible"])
                yield result


def report():
    records=list(classifiers())
    assert len(records)==90
    hits=[r for r in records if r['B']>EPS]
    assert len(hits)==44 and sum(x['eligible']==1 for x in hits)==30
    assert all(x['G_pp']>100*EPS for x in hits)
    assert sum(x['death']<=x['largest_step'] for x in hits)==7
    write(OUT/'epoch_checks.csv',records)


def adversarial():
    out = OUT/"minmax"
    out.mkdir(exist_ok=True, parents=True)
    sampled = list(games())
    assert len(sampled)==30 and all(x["joint_B"]>0 for x in sampled)
    assert all(x["death"]>x["largest_step"] for x in sampled if x["stride"]==1)
    write(out/"gan_sampling.csv",sampled)
    with np.load(root/"minmax"/"checkpoints.npz") as paths:
        matched = [r for seed in range(5)
                   for r in match_segments(dist(paths[f"gan{seed}"]), seed)]
    assert len(matched)==258
    assert sum(x["seed"]==0 and x["bound"]>.05 for x in matched)==17
    write(out/"gan_matching.csv",matched)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-only",action="store_true")
    args = parser.parse_args()
    adversarial()
    if not args.games_only:
        report()
