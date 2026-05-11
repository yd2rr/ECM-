import numpy as np


def knndsval1(xtrain, ytrain, K, gamm, alpha, loo, xtest):
    ntrain, nent = xtrain.shape
    M = np.max(ytrain)

    if loo:
        xtest = xtrain.copy()

    ntest, _ = xtest.shape

    # 计算K近邻距离和索引
    dst = []
    ist = []
    for i in range(ntest):
        # 计算当前测试样本与所有训练样本的欧氏距离
        dist = np.sum(((np.ones((ntrain, 1)) * xtest[i, :]) - xtrain) ** 2, axis=1)
        dss = np.sort(dist)
        iss = np.argsort(dist)
        # 跳过自身（loo=1时），取K个近邻
        dst.append(dss[1 + loo: K + loo])
        ist.append(iss[1 + loo: K + loo])
    dst = np.array(dst).T  # 转置匹配MATLAB维度
    ist = np.array(ist).T

    # 计算BPA
    m = classdstst(alpha, gamm, xtest, dst, ist, ytrain, K)
    temp = m[:, :M].T
    L = np.argmax(temp, axis=0) + 1  # MATLAB索引从1开始，加1匹配
    return m, L


def classdstst(alpha, gamm, xtst, ds, is_idx, ytrain, K):
    N = xtst.shape[0]
    M = np.max(ytrain)
    m = np.vstack([np.zeros((M, N)), np.ones((1, N))])  # 初始化BPA

    for i in range(N):
        for j in range(K - 1):  # MATLAB j=1:K-1 → Python 0:K-2
            m1 = np.zeros((M + 1, 1))
            # 获取近邻的类别
            cls = ytrain[is_idx[j, i]] - 1  # Python索引从0开始
            m1[cls] = alpha * np.exp(-(gamm[cls] ** 2) * ds[j, i])
            m1[M] = 1 - m1[cls]

            # Dempster组合规则
            m[:M, i] = (m1[:M].flatten() * m[:M, i] +
                        m1[:M].flatten() * m[M, i] +
                        m[:M, i] * m1[M])
            m[M, i] = m1[M] * m[M, i]

    # 归一化
    m = m / np.sum(m, axis=0, keepdims=True)
    m = m.T  # 转置匹配MATLAB输出
    return m