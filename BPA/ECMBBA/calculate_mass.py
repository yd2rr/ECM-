import numpy as np
from scipy.spatial.distance import cdist


def calculate_mass(x, gplus, c, Class_num, beta, alpha, delta):
    """
    计算mass函数
    参数:
        x: 测试特征 (n, d)
        gplus: 焦元中心 (2^K-1, d)
        c: 焦元基数 (2^K-1,)
        Class_num: 类别数K
        beta: 超参数
        alpha: 超参数
        delta: 超参数
    返回:
        Mass: (n, 2^K) 数组，第一列为空集mass，其余为各焦元
    """
    K = Class_num
    nbFoc = 2 ** K
    n, _ = x.shape
    delta2 = delta ** 2

    # 计算距离项D
    dist = cdist(x, gplus, 'euclidean')+ (delta2) ** (-(beta - 1))
    D = dist ** (-2 / (beta - 1))

    # 计算C和CC
    C = np.tile(c ** (-alpha / (beta - 1)), (n, 1))
    temp = np.sum(D * C, axis=1) + (delta2) ** (-(beta - 1))
    CC = np.tile(temp.reshape(-1, 1), (1, nbFoc - 1))

    # 计算mass
    m = (D * C) / CC
    m_empty = 1 - np.sum(m, axis=1)  # 空集mass
    Mass = np.hstack([m_empty.reshape(-1, 1), m])

    return Mass