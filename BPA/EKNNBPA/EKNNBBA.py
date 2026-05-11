import numpy as np


def EKNNBBA(train_data, train_label, test_data, k):
    gamm, alpha = knndsinit(train_data, train_label)
    m, L = knndsval(train_data, train_label, k, gamm, alpha, 0, test_data)

    p, q = m.shape
    mass = np.zeros((p, 2 ** (q - 1)))
    for i in range(q - 1):
        mass[:, 2 ** i] = m[:, i]  # MATLAB索引从1开始，Python从0，需偏移
    mass[:, 2 ** (q - 1) - 1] = m[:, q - 1]
    return mass


# 依赖函数需在同一文件或导入
from .knndsinit import knndsinit
from .knndsval import knndsval