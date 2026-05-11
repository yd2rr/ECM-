import numpy as np


def OWA(C, method):
    """
    OWA算子融合mass函数
    输入:
        C: k*n矩阵，每行是一个专家对n个样本的评价
        method: 1(cowa-er) / 2(fcowa-er)
    输出:
        mass_f: 融合后的mass矩阵
    """
    k, n = C.shape
    cPess = np.min(C, axis=1)
    cOpti = np.max(C, axis=1)
    E = np.vstack([cPess, cOpti])

    if method == 1:
        # cowa-er
        E_N = E / np.max(E)
        mass = np.zeros((k, 2 ** k))
        for i in range(k):
            mass[i, 2 ** i] = E_N[0, i]  # 索引偏移
            mass[i, 2 ** k - 2 ** i] = 1 - E_N[1, i]
            mass[i, 2 ** k - 1] = E_N[1, i] - E_N[0, i]
        mass_f = DSFusionMatrix(mass, 2)

    elif method == 2:
        # fcowa-er
        E[0, :] = E[0, :] / np.max(E[0, :]) if np.max(E[0, :]) != 0 else E[0, :]
        E[1, :] = E[1, :] / np.max(E[1, :]) if np.max(E[1, :]) != 0 else E[1, :]

        mpess = alpha_cut(E[0, :])
        mopti = alpha_cut(E[1, :])
        mass = np.vstack([mpess, mopti])
        mass_f = DSFusionMatrix(mass, 2)
    else:
        raise ValueError("method must be 1 or 2")
    return mass_f


def alpha_cut(v):
    k = len(v)
    v = v / np.max(v) if np.max(v) != 0 else v
    m = np.zeros(2 ** k)

    w = [2 ** (i) for i in range(k)]  # 索引偏移
    flag = np.zeros(k)

    # 降序排序
    value_sort = np.sort(v)[::-1]
    idx_sort = np.argsort(v)[::-1]
    value = value_sort[:-1] - value_sort[1:]

    for i in range(len(value)):
        flag[idx_sort[i]] = 1
        idx = int(np.sum(w * flag))  # 焦元索引
        m[idx] = value[i]
    m[-1] = value_sort[-1]
    return m


# 需补充DSFusionMatrix函数（Dempster组合规则）
def DSFusionMatrix(mass, n_experts):
    """
    Dempster组合多专家mass矩阵
    输入:
        mass: 专家mass矩阵 (n_experts, 2^K)
        n_experts: 专家数
    输出:
        mass_f: 融合后的mass (1, 2^K)
    """
    k = mass.shape[1]
    mass_f = np.ones(k)
    for i in range(n_experts):
        mass_f = dempster_combine(mass_f, mass[i, :])
    return mass_f


def dempster_combine(m1, m2):
    """
    两个mass函数的Dempster组合
    """
    k = len(m1)
    mass = np.zeros(k)
    # 遍历所有焦元组合
    for i in range(k):
        if m1[i] == 0:
            continue
        for j in range(k):
            if m2[j] == 0:
                continue
            # 焦元交运算（二进制位与）
            idx = i & j
            mass[idx] += m1[i] * m2[j]
    # 归一化（排除空集）
    if mass[0] < 1:
        mass[1:] = mass[1:] / (1 - mass[0])
        mass[0] = 0
    return mass