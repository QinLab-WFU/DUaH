import numpy as np
import torch


def mixup(x, y, alpha):
    batch_size = x.shape[0]

    _lambda = np.random.beta(alpha, alpha)
    indices = torch.randperm(batch_size, device=x.device)

    mixed_x = _lambda * x + (1 - _lambda) * x[indices, :]
    y_a, y_b = y, y[indices]

    return mixed_x, y_a, y_b, _lambda


if __name__ == "__main__":
    from _utils import gen_test_data

    device = "cuda:1"

    B, C, K = 4, 10, 8
    e, t, l = gen_test_data(B, C, K, device=device)
