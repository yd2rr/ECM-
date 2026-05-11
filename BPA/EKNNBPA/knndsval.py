import numpy as np


def knndsval(xtrain, ytrain, K, gamm, alpha, loo, xtest):
    ntrain, nent = xtrain.shape
    M = np.max(ytrain)

    if loo:
        xtest = xtrain.copy()

    ntest, _ = xtest.shape

    # 计算K近邻
    dst = []
    ist = []
    for i in range(ntest):
        dist = np.sum(((np.ones((ntrain, 1)) * xtest[i, :]) - xtrain) ** 2, axis=1)
        dss = np.sort(dist)
        iss = np.argsort(dist)
        dst.append(dss[loo: K + loo])  # Python切片左闭右开，匹配MATLAB
        ist.append(iss[loo: K + loo])
    dst = np.array(dst).T
    ist = np.array(ist).T

    # 计算BPA
    m = classdstst(alpha, gamm, xtest, dst, ist, ytrain, K)
    temp = m[:, :M].T
    L = np.argmax(temp, axis=0) + 1  # 转1索引
    return m, L


def classdstst(alpha, gamm, xtst, ds, is_idx, ytrain, K):
    N = xtst.shape[0]
    M = np.max(ytrain)
    m = np.vstack([np.zeros((M, N)), np.ones((1, N))])

    for i in range(N):
        for j in range(K):
            m1 = np.zeros((M + 1, 1))
            cls = ytrain[is_idx[j, i] - 1] - 1  # 双转0索引
            m1[cls] = alpha * np.exp(-(gamm[cls] ** 2) * ds[j, i])
            m1[M] = 1 - m1[cls]

            # Dempster组合
            m[:M, i] = (m1[:M].flatten() * m[:M, i] +
                        m1[:M].flatten() * m[M, i] +
                        m[:M, i] * m1[M])
            m[M, i] = m1[M] * m[M, i]

    # 归一化
    m = m / np.sum(m, axis=0, keepdims=True)
    m = m.T
    return m