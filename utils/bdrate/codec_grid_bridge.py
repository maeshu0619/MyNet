"""Integer preimages of an intended codec grid, without changing the codec.

SparsePCGC's PLY reader truncates XYZ to int32 BEFORE voxel division. At
v=1.25, a dequantized q=3 point (XYZ=3.75) would become q=2. For v>=1,
nearest integer representatives reproduce q. Integer GT is unchanged.
"""
import numpy as np


def integer_grid_preimage(points, voxel_size):
    x=np.asarray(points);v=float(voxel_size)
    if not np.isfinite(x).all() or not np.isfinite(v) or v<=0:raise ValueError('Invalid codec grid input')
    if np.array_equal(x,np.trunc(x)):return None
    q=np.rint(x/v)
    if not np.allclose(x,q*v,rtol=0.,atol=1e-6):return None
    if v<1.:raise ValueError('Native int32 reader cannot represent all sub-unit codec grid sites')
    representative=np.rint(x)
    if not np.array_equal(np.rint(representative/v),q):raise ValueError('Cannot preserve requested codec grid')
    return representative
