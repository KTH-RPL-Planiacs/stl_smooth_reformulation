import numpy as np


def linear_intepolate(arr, new_len):
    old_len = arr.shape[1]
    if new_len == old_len:
        return arr.copy()
    pos = np.linspace(0.0, old_len - 1, num=new_len)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, old_len - 1)
    alpha = pos - i0
    left = arr[:, i0]
    right = arr[:, i1]
    new_arr = left * (1.0 - alpha) + right * alpha
    return np.concatenate([arr[:, 0:1], new_arr], axis=1)
