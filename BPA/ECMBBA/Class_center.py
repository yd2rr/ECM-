import numpy as np


def Class_center(label_data, label_label):
    """
    计算每个焦元的中心gplus和焦元基数c
    参数:
        label_data: 带标签的特征矩阵 (N, d)
        label_label: 标签向量 (N,)
    返回:
        gplus: 焦元中心矩阵 (2^K -1, d)，K为类别数
        c: 焦元基数 (2^K -1,)
    """
    K = len(np.unique(label_label))
    _, m = label_data.shape
    nbFoc = 2 ** K

    # 生成焦元矩阵F (2^K, K)
    ii = np.arange(1, nbFoc + 1)
    F = np.zeros((len(ii), K), dtype=int)
    for i in range(K):
        F[:, i] = np.bitwise_and(ii - 1, 1 << i) >> i  # 位运算生成焦元

    # 计算焦元基数c（跳过空集）
    c = np.sum(F[1:, :], axis=1)

    # 计算类中心g (K, d)
    g = np.zeros((K, m))
    for i in range(K):
        idx = np.where(label_label == (i))[0]  # 假设标签是1-K
        g[i, :] = np.sum(label_data[idx, :], axis=0) / len(idx)

    # 计算增强焦元中心gplus
    gplus = []
    for i in range(1, nbFoc):  # 跳过空集
        fi = F[i, :]
        truc = np.tile(fi.reshape(-1, 1), (1, m))
        sum_truc = np.sum(fi)
        if sum_truc == 0:
            gplus.append(np.zeros(m))
        else:
            gplus.append(np.sum(g * truc, axis=0) / sum_truc)
    gplus = np.array(gplus)

    return gplus, c