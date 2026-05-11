import numpy as np


def EKNNBBA_train(Xtrain, ytrain, k):
    gamm, alpha = knndsinit(Xtrain, ytrain)
    ntrain = len(ytrain)

    m, _ = knndsval1(Xtrain, ytrain, k, gamm, alpha, 0, Xtrain)

    p, q = m.shape
    mass = np.zeros((p, 2 ** (q - 1)))
    for i in range(q - 1):
        mass[:, 2 ** i] = m[:, i]  # 索引偏移
    mass[:, 2 ** (q - 1) - 1] = m[:, q - 1]
    return mass


# 依赖导入
from .knndsinit import knndsinit
from .knndsval1 import knndsval1