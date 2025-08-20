import numpy as np

# --- Tensor is a container of data. Generalized matrix representation (rank-n or n-dim)

# Scalars (rank-0 | 0D tensors)
# shape ()
x = np.array(12)
print(x, x.ndim)

# Vectors (rank-1 | 1D tensors)
# shape (5, )
x = np.array([1,2,3,4,5])
print(x, x.ndim)

# Matrices (rank-2 | 2D tensors)
# shape (3, 5)
x = np.array([
    [1,2,3,4,5],
    [6,7,8,9,10],
    [11,12,13,14,15],
])
print(x, x.ndim)

# Rank-3 and higher rank tensors (rank-3 | 3D tensors)
# shape (3, 3, 5)
x = np.array([
    [
        [1,2,3,4,5],
        [6,7,8,9,10],
        [11,12,13,14,15],
    ],
    [
        [16,17,18,19,20],
        [22,23,24,25,26],
        [27,28,29,30,31],
    ],
    [
        [32,33,34,35,36],
        [44,45,46,47,48],
        [49,50,51,52,53],
    ]
])
print(x, x.ndim)

# --- Real world examples of data tensors

# Vector data (rank-2) --> (samples, features)
# Timeseries/sequence data (rank-3) --> (samples, timesteps, features)
# Images (rank-4) --> (samples, height, width, channels) --> (samples, height, width, channels)
# Video (rank-5) --> (samples, frames, height, width, channels)