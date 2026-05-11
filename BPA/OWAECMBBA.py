import numpy as np


def OWA_decision(Mass, Class_num, owa_weights=None):
    """
    OWA决策融合模块：从Mass矩阵得到最终分类结果
    参数:
        Mass: (n, 2^K) Mass矩阵（第一列为空集，后续为非空焦元）
        Class_num: 类别数K
        owa_weights: OWA权重向量（长度=2^K-1，对应非空焦元），默认w1=0.6, w2=0.2（K=2）
    返回:
        pred_labels: (n,) 最终分类标签（1~K）
    """
    K = Class_num
    nbFoc = 2 ** K
    n = Mass.shape[0]

    # 1. 初始化OWA权重（默认K=2，非空焦元：{1}, {2}, {1,2}）
    if owa_weights is None:
        if K == 2:
            owa_weights = np.array([0.6, 0.6, 0.2])  # 单类权重0.6，多类权重0.2
        else:
            # 通用规则：单类焦元权重0.6，多类焦元权重=0.6/(c)（c为焦元基数）
            c = get_focal_cardinality(K)  # 调用Class_center中的逻辑生成焦元基数
            owa_weights = np.where(c == 1, 0.6, 0.6 / c)

    # 2. 提取非空焦元的Mass（去掉第一列空集）
    mass_non_empty = Mass[:, 1:]  # (n, 2^K-1)

    # 3. 生成“焦元-类别”关联矩阵（哪些焦元包含哪些类别）
    focal_class_matrix = get_focal_class_matrix(K)  # 比如K=2时：[[1,0],[0,1],[1,1]]

    # 4. 计算每个类别的OWA得分
    class_scores = np.zeros((n, K))
    for i in range(n):
        for cls in range(K):
            # 该类别对应的所有焦元的索引
            focal_indices = np.where(focal_class_matrix[:, cls] == 1)[0]
            # 求和：Mass×OWA权重
            class_scores[i, cls] = np.sum(mass_non_empty[i, focal_indices] * owa_weights[focal_indices])

    # 5. 取得分最高的类别作为预测结果（+1是因为类别从1开始）
    pred_labels = np.argmax(class_scores, axis=1) + 1

    return pred_labels


# 辅助函数：生成焦元-类别关联矩阵（K=2时：[[1,0],[0,1],[1,1]]）
def get_focal_class_matrix(K):
    nbFoc = 2 ** K
    ii = np.arange(1, nbFoc + 1)
    F = np.zeros((len(ii), K), dtype=int)
    for i in range(K):
        F[:, i] = np.bitwise_and(ii - 1, 1 << i) >> i
    return F[1:]  # 跳过空集


# 辅助函数：生成焦元基数
def get_focal_cardinality(K):
    focal_matrix = get_focal_class_matrix(K)
    return np.sum(focal_matrix, axis=1)


# 测试示例（对接你之前的Mass矩阵）
if __name__ == "__main__":
    # 假设K=2，Mass矩阵（2个样本，4列：空集, {1}, {2}, {1,2}）
    Mass = np.array([[0, 0.8, 0.1, 0.1], [0, 0.2, 0.1, 0.7]])
    # OWA决策
    pred = OWA_decision(Mass, Class_num=2)
    print("OWA分类结果：", pred)  # 输出 [1, 1]