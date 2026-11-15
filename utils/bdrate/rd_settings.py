"""Explicit SparsePCGC AE/SR settings and native inference consistency."""


def fixed_sparsepcgc_points(scale_ae, scale_sr, voxel_sizes):
    """Keep the trained AE/SR fixed; vary only the real codec voxel_size."""
    return [dict(scale_ae=scale_ae, scale_sr=scale_sr, voxel_size=float(size))
            for size in voxel_sizes]


def sparsepcgc_network_switches(scale_ae, scale_sr, native_bit_depth):
    """Existing parser requires AE + SR + m == native_bit_depth."""
    values = (scale_ae, scale_sr, native_bit_depth)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError('SparsePCGC AE/SR/native_bit_depth must be integers')
    if scale_ae not in (0, 1) or scale_sr < 0 or native_bit_depth <= 0:
        raise ValueError('Invalid SparsePCGC AE/SR/native_bit_depth')
    coded_depth = native_bit_depth-scale_ae-scale_sr
    if coded_depth < 1:
        raise ValueError('SparsePCGC needs native_bit_depth - AE - SR >= 1 coded level')
    return [
        '--sparsepcgc_scale_ae', str(scale_ae),
        '--sparsepcgc_scale_sr', str(scale_sr),
        '--sparsepcgc_scale_m', str(coded_depth),
        '--sparsepcgc_native_bit_depth', str(native_bit_depth),
        '--sparsepcgc_dense_scale_ae_list', str(scale_ae),
        '--sparsepcgc_dense_scale_sr_list', str(scale_sr),
    ]
