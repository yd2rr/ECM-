import numpy as np


def knndsfit(x, S, K, gamm, version=0, param=None):
    """
    训练KNN-DS模型，优化参数并计算训练误差
    """
    Napp, nent = x.shape
    ncl = np.max(S)

    # 参数默认值
    if param is None:
        if version == 0:
            param = [0.95]
        else:
            param = [0.95, 100, 0.1, 1e-6]
    alpha = param[0]

    # 计算训练集的K近邻
    ds = []
    is_idx = []
    for i in range(Napp):
        dist = np.sum(((np.ones((Napp, 1)) * x[i, :]) - x) ** 2, axis=1)
        dss = np.sort(dist)
        iss = np.argsort(dist)
        ds.append(dss[1:K + 1])  # 跳过自身
        is_idx.append(iss[1:K + 1])
    ds = np.array(ds).T
    is_idx = np.array(is_idx).T

    # 优化gamma参数
    if version == 1:
        gamm = gamm.flatten()
        gamm = optimds(x, S, gamm, ds, is_idx, K, param)

    # 计算训练误差
    err, _, _ = classds(alpha, gamm, ds, is_idx, S, K)
    return gamm, alpha, err


def optimds(x, S, gamm, ds, is_idx, K, param):
    M = np.max(S)
    N = len(S)
    Ident = np.eye(M)
    T = Ident[:, S - 1]  # S从1开始→转0索引

    alpha, maxiter, eta, gain_min = param[0], param[1], param[2], param[3]
    a, b, c = 1.2, 0.8, 0.5
    mi, mx = 1e-4, 1e6

    pas = eta * np.ones(M)
    it = 0
    gain = 1.0
    P = gamm.copy()

    # 初始梯度计算
    Errcou1, Dp = gradientds(S, ds, is_idx, P, alpha, K)
    Pp = P.copy()
    Errcop = Errcou1 + 1

    while gain >= gain_min and it <= maxiter:
        it += 1
        Errco, D = gradientds(S, ds, is_idx, P, alpha, K)

        if np.isnan(gain) or np.isinf(gain):
            gain = 1.0

        if Errco > Errcop:
            P = Pp.copy()
            D = Dp.copy()
            pas = pas * c
            P = P - pas * D
        else:
            gain = 0.9 * gain + 0.1 * np.abs(Errcop - Errco)
            Pp = P.copy()
            test = (D * Dp) >= 0
            pas = (test * a + (~test) * b) * pas
            pas = np.clip(pas, mi, mx)
            Dp = D.copy()
            P = P - pas * D
            Errcop = Errco

        gamm = P.copy()
    return gamm


def gradientds(S, ds, is_idx, P, alpha, K):
    N = len(S)
    M = np.max(S)
    Ident = np.eye(M)
    T = Ident[:, S - 1]

    gama = P[:M]
    Dgama = np.zeros(M)
    Dsgama = np.zeros((M, N))

    # 初始化BPA
    mk = np.vstack([np.zeros((M, N)), np.ones((1, N))])
    mm = mk.copy()
    ss = np.zeros((K, N))
    s = np.zeros((K, N))
    lamda = 1 / M

    # 计算mk
    for k in range(K):
        Is = S[is_idx[k, :] - 1]  # 转0索引
        Tk = np.zeros((M, N))
        for j in range(M):
            pos = np.where(Is == (j + 1))[0]
            if len(pos) > 0:
                Tk[j, pos] = 1

        G = (gama ** 2).reshape(-1, 1) @ np.ones((1, N)) * Tk
        gam = np.max(G, axis=0)
        ss[k, :] = np.exp(-gam * ds[k, :])
        s[k, :] = alpha * ss[k, :]

        m = np.vstack([Tk * (np.ones((M, 1)) @ s[k:k + 1, :]), 1 - s[k, :]])
        # Dempster组合
        mk[:M, :] = (mk[:M, :] * (m[:M, :] + np.ones((M, 1)) @ m[M:M + 1, :]) +
                     m[:M, :] * (np.ones((M, 1)) @ mk[M:M + 1, :]))
        mk[M, :] = mk[M, :] * m[M, :]

    # 归一化
    Kn = np.sum(mk, axis=0)
    mkn = mk / (np.ones((M + 1, 1)) @ Kn.reshape(1, -1))
    Q = mkn[:M, :] + lamda * (np.ones((M, 1)) @ mkn[M:M + 1, :]) - T
    ERR = 0.5 * np.mean(np.sum(Q ** 2, axis=0))

    # 梯度计算
    Dsm = np.zeros((M + 1, N))
    for k in range(K):
        Is = S[is_idx[k, :] - 1]
        Tk = np.zeros((M, N))
        for j in range(M):
            pos = np.where(Is == (j + 1))[0]
            if len(pos) > 0:
                Tk[j, pos] = 1

        m = np.vstack([Tk * (np.ones((M, 1)) @ s[k:k + 1, :]), 1 - s[k, :]])
        zero_pos = np.where(m[M, :] == 0)[0]
        if len(zero_pos) > 1:
            Dsgama = 1e10 * np.ones((M, N))
            break

        # 计算mm
        mm[M, :] = mk[M, :] / m[M, :]
        H = np.ones((M, 1)) @ mm[M:M + 1, :]
        mm[:M, :] = (mk[:M, :] - H * m[:M, :]) / (m[:M, :] + np.ones((M, 1)) @ m[M:M + 1, :])

        v = np.zeros((M, N))
        v[:M, :] = (mm[:M, :] + np.ones((M, 1)) @ mm[M:M + 1, :]) * Tk - mm[:M, :]
        DsK = np.sum(v, axis=0) - mm[M, :]

        # 计算Dsm
        Dsm[:M, :] = ((np.ones((M, 1)) @ Kn.reshape(1, -1)) * v -
                      mk[:M, :] * (np.ones((M, 1)) @ DsK.reshape(1, -1))) / (np.ones((M, 1)) @ (Kn ** 2).reshape(1, -1))
        Dsm[M, :] = (-Kn * mm[M, :] - mk[M, :] * DsK) / (Kn ** 2)

        Ds = np.sum(Q * (Dsm[:M, :] + lamda * (np.ones((M, 1)) @ Dsm[M:M + 1, :])), axis=0)
        Dsgama -= 2 * gama.reshape(-1, 1) * (Ds * ds[k, :] * s[k, :]) * Tk

    Dgama = np.mean(Dsgama, axis=1)
    D = Dgama
    return ERR, D


def classds(alpha, gamm, ds, is_idx, S, K):
    N = len(S)
    ncl = np.max(S)
    m = np.vstack([np.zeros((ncl, N)), np.ones((1, N))])

    for i in range(N):
        for j in range(K):
            m1 = np.zeros((ncl + 1, 1))
            # 近邻类别（转0索引）
            cls = S[is_idx[j, i] - 1] - 1
            m1[cls] = alpha * np.exp(-(gamm[cls] ** 2) * ds[j, i])
            m1[ncl] = 1 - m1[cls]

            # Dempster组合
            m[:ncl, i] = (m1[:ncl].flatten() * m[:ncl, i] +
                          m1[:ncl].flatten() * m[ncl, i] +
                          m[:ncl, i] * m1[ncl])
            m[ncl, i] = m1[ncl] * m[ncl, i]

    # 归一化
    m = m / np.sum(m, axis=0, keepdims=True)
    # 预测标签
    temp = m[:ncl, :].T
    L = np.argmax(temp, axis=1) + 1  # 转1索引
    # 计算误差
    err = len(np.where(L != S)[0]) / N
    return err, m.T, L