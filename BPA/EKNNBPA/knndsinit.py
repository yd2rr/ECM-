import numpy as np


def knndsinit(x, S):
    """
    初始化BPA的gamma和alpha参数
    gamma: 每个类内样本平均距离的倒数
    alpha: 固定0.95
    """
    Napp, nent = x.shape
    M = np.max(S)
    Dm = np.zeros(M)

    for i in range(M):
        # 找到第i+1类的样本（MATLAB i=1:M → Python i=0:M-1）
        ii = np.where(S == (i + 1))[0]
        Nii = len(ii)
        if Nii < 2:
            Dm[i] = 1e-6  # 避免除零
            continue

        # 计算类内两两距离
        D = np.zeros((Nii, Nii))
        for j in range(Nii):
            diff = np.ones((Nii, 1)) * x[ii[j], :] - x[ii, :]
            D[j, :] = np.sqrt(np.sum(diff ** 2, axis=1))

        # 平均距离（排除对角线）
        sum_D = np.sum(D) - np.sum(np.diag(D))
        Dm[i] = sum_D / (Nii * (Nii - 1))

    gamm = 1 / Dm
    gamm = gamm.reshape(-1, 1)  # 列向量
    alpha = 0.95
    return gamm, alpha