"""Independent finite checks for zero births, repeated points."""
from itertools import permutations
import numpy as np
from ripser import ripser
from metrics import bars, dist
from check_intervals import intervals

from minmax import measure
from resnet20 import best


def small_examples():
    # Zero-length sides and positive diagonals, a nonmetric dissimilarity.
    d = np.array([[0.,0,1,0],[0.,0,0,1],[1.,0,0,0],[0.,1,0,0]])
    for order in permutations(range(4)):
        x = d[np.ix_(order,order)]
        np.testing.assert_array_equal(bars(x), [[0.,1.]])
        peak, score = intervals(x)
        assert score.max()==best(x)[0]==1
        assert np.any(np.triu((x==0)&(peak>=1),1))
    # A duplicated start leaves some undefined pairs. When all valid
    # ratios are zero, the earliest valid pair must still win.
    for values, expected in [([0,0,1,2],(0,0,2)), ([0,4,10,4],(1,1,3)),
                             ([0,1,0],(1,0,2)), ([0,2,1],(.5,0,2))]:
        points = np.array(values,dtype=float)[:,None]
        d = dist(points)
        result = measure(points)
        assert best(d) == expected == (result['direct'],result['start'],result['end'])
        assert len(bars(d))==0
    square = dist(np.array([[0.,0],[1,0],[1,1],[0,1]]))
    np.testing.assert_allclose(bars(square), [[1,np.sqrt(2)]])
    assert best(square) == (1-1/np.sqrt(2),0,3)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without optimization.')
    small_examples()

    print('Edge cases passed.')
