import numpy as np
from Class_center import Class_center
from calculate_mass import calculate_mass
from ucimlrepo import fetch_ucirepo

# 这个是车子的数据
# # fetch dataset
# car_evaluation = fetch_ucirepo(id=19)
#
# # data (as pandas dataframes)
# X = car_evaluation.data.features
# y = car_evaluation.data.targets
#
# # metadata
# print(car_evaluation.metadata)
#
# # variable information
# print(car_evaluation.variables)

#这个是鸢尾花的数据
from ucimlrepo import fetch_ucirepo

# fetch dataset
iris = fetch_ucirepo(id=53)

# data (as pandas dataframes)
X = iris.data.features
y = iris.data.targets

# metadata
print(iris.metadata)

# variable information
print(iris.variables)


def ECMBBA(train_data, train_label, test_data, beta, alpha, delta):
    """
    ECMBBA主函数
    参数:
        train_data: 训练特征 (N, d)
        train_label: 训练标签 (N,)
        test_data: 测试特征 (n, d)
        beta/alpha/delta: 超参数
    返回:
        Mass: 测试样本的mass矩阵
    """
    gplus, c = Class_center(train_data, train_label)
    k = len(np.unique(train_label))
    Mass = calculate_mass(test_data, gplus, c, k, beta, alpha, delta)
    return Mass



# ==================== ECMBBA使用示例 ====================
if __name__ == "__main__":
    # 1. 构造测试数据
    # 固定随机种子，保证每次运行数据一样
    np.random.seed(42)

    # ==================== 1. 生成100个训练数据（2类，每类50个）====================
    n_class = 50  # 每类50个
    # 类别1：围绕 [1, 2] 生成高斯数据
    class1_data = np.random.normal(loc=[1.0, 2.0], scale=0.15, size=(n_class, 2))
    class1_label = np.ones(n_class)  # 标签1

    # 类别2：围绕 [3.0, 4.0] 生成高斯数据
    class2_data = np.random.normal(loc=[3.0, 4.0], scale=0.15, size=(n_class, 2))
    class2_label = np.full(n_class, 2)  # 标签2
    # 拼接训练集
    train_data = np.vstack((class1_data, class2_data))
    train_label = np.hstack((class1_label, class2_label))
    # train_data = np.array([[1.0, 2.0], [1.2, 2.1], [3.0, 4.0], [3.1, 4.2],])
    # train_label = np.array([1, 1, 2, 2])
    test_data = np.array([[2.1, 2.05], [3.05, 4.1]])
    test_data = np.array([
        [1.05, 2.08], [1.12, 1.95], [0.95, 2.1], [1.08, 2.02], [1.15, 1.98],
        [3.02, 4.05], [2.95, 4.12], [3.08, 3.97], [2.98, 4.03], [3.05, 4.1]
    ])
    # 2. 计算ECMBBA的Mass
    mass_ecmbba = ECMBBA(train_data, train_label, test_data, beta=2, alpha=1, delta=10)
    print("ECMBBA Mass矩阵：")
    print(mass_ecmbba)
    print(f"Mass形状：{mass_ecmbba.shape} (行数=测试样本数，列数=2^K K=类别数)")

    # ==================== EKNNBBA使用示例 ====================
    # 计算EKNNBBA的Mass（K=3近邻）
    mass_eknnbba = EKNNBBA(train_data, train_label, test_data, k=3)
    print("\nEKNNBBA Mass矩阵：")
    print(mass_eknnbba)
    print(f"Mass形状：{mass_eknnbba.shape}")