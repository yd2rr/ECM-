import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from Class_center import Class_center
from calculate_mass import calculate_mass
from ucimlrepo import fetch_ucirepo

# ====================== 加载鸢尾花数据集 ======================
iris = fetch_ucirepo(id=53)
X = iris.data.features.values
y = iris.data.targets.values.ravel()

# 标签编码为 0,1,2
le = LabelEncoder()
y = le.fit_transform(y)

# 划分训练集 / 测试集
train_data, test_data, train_label, test_label = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ====================== ECMBBA 函数 ======================
def ECMBBA(train_data, train_label, test_data, beta, alpha, delta):
    train_label = LabelEncoder().fit_transform(train_label)
    gplus, c = Class_center(train_data, train_label)
    k = len(np.unique(train_label))
    Mass = calculate_mass(test_data, gplus, c, k, beta, alpha, delta)
    return Mass

# ====================== OWA 决策函数（你给的） ======================
def OWA_decision(Mass, Class_num, owa_weights=None):
    K = Class_num
    nbFoc = 2 ** K
    n = Mass.shape[0]

    if owa_weights is None:
        if K == 2:
            owa_weights = np.array([0.6, 0.6, 0.2])
        else:
            c = get_focal_cardinality(K)
            owa_weights = np.where(c == 1, 0.6, 0.6 / c)

    mass_non_empty = Mass[:, 1:]
    focal_class_matrix = get_focal_class_matrix(K)

    class_scores = np.zeros((n, K))
    for i in range(n):
        for cls in range(K):
            focal_indices = np.where(focal_class_matrix[:, cls] == 1)[0]
            class_scores[i, cls] = np.sum(mass_non_empty[i, focal_indices] * owa_weights[focal_indices])

    pred_labels = np.argmax(class_scores, axis=1)  # 这里不+1，与真实标签0,1,2匹配
    return pred_labels

def get_focal_class_matrix(K):
    nbFoc = 2 ** K
    ii = np.arange(1, nbFoc + 1)
    F = np.zeros((len(ii), K), dtype=int)
    for i in range(K):
        F[:, i] = np.bitwise_and(ii - 1, 1 << i) >> i
    return F[1:]

def get_focal_cardinality(K):
    focal_matrix = get_focal_class_matrix(K)
    return np.sum(focal_matrix, axis=1)

# ====================== 主程序：运行 + 决策 + 算准确率 ======================
if __name__ == "__main__":
    np.random.seed(42)

    # 1. 运行 ECMBBA 得到 Mass 矩阵
    print("正在计算 ECMBBA 证据函数...")
    mass_ecmbba = ECMBBA(train_data, train_label, test_data, beta=2, alpha=1, delta=10)

    # 2. OWA 决策得到分类结果
    K = len(np.unique(train_label))
    pred_labels = OWA_decision(mass_ecmbba, Class_num=K)

    # 3. 计算准确率
    correct = np.sum(pred_labels == test_label)
    total = len(test_label)
    acc = correct / total

    # ==================== 输出结果 ====================
    print("="*60)
    print("            鸢尾花数据集 - ECMBBA+OWA 分类结果")
    print("="*60)
    print(f"训练样本数: {train_data.shape[0]}")
    print(f"测试样本数: {test_data.shape[0]}")
    print(f"类别数量  : {K}")
    print("-"*60)
    print("真实标签 :", test_label)
    print("预测标签 :", pred_labels)
    print("-"*60)
    print(f"正确分类数: {correct}")
    print(f"总测试数  : {total}")
    print(f"分类准确率: {acc:.4f} ({acc*100:.2f}%)")
    print("="*60)