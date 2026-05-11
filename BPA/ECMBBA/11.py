import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from ucimlrepo import fetch_ucirepo
from Class_center import Class_center
from calculate_mass import calculate_mass


# ====================== ECMBBA 函数 ======================
def ECMBBA(train_data, train_label, test_data, beta, alpha, delta):
    train_label = LabelEncoder().fit_transform(train_label)
    gplus, c = Class_center(train_data, train_label)
    k = len(np.unique(train_label))
    Mass = calculate_mass(test_data, gplus, c, k, beta, alpha, delta)
    return Mass


# ====================== OWA 决策函数 ======================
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

    pred_labels = np.argmax(class_scores, axis=1)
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


# ====================== 评估函数 ======================
def evaluate(name, X, y, test_size=0.3, random_state=42):
    print(f"\n{'='*60}")
    print(f"  数据集: {name}")
    print(f"  样本数: {X.shape[0]}, 特征数: {X.shape[1]}, 类别数: {len(np.unique(y))}")
    print(f"{'='*60}")

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 标签编码
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # 划分训练/测试集
    train_data, test_data, train_label, test_label = train_test_split(
        X_scaled, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    print(f"  训练样本数: {train_data.shape[0]}")
    print(f"  测试样本数: {test_data.shape[0]}")
    print(f"  测试占比  : {test_size*100:.0f}%")

    # 超参数网格
    beta_list = [1.5, 2, 3]
    alpha_list = [0.5, 1, 2]
    delta_list = [5, 10, 20]

    best_acc = 0
    best_params = {}

    for beta in beta_list:
        for alpha in alpha_list:
            for delta in delta_list:
                mass = ECMBBA(train_data, train_label, test_data, beta, alpha, delta)
                K = len(np.unique(train_label))
                pred = OWA_decision(mass, Class_num=K)
                acc = np.mean(pred == test_label)

                if acc > best_acc:
                    best_acc = acc
                    best_params = {'beta': beta, 'alpha': alpha, 'delta': delta}

                print(f"    beta={beta:.1f}, alpha={alpha:.1f}, delta={delta:2d} -> acc={acc:.4f}")

    # 最优参数结果
    mass = ECMBBA(train_data, train_label, test_data,
                  best_params['beta'], best_params['alpha'], best_params['delta'])
    K = len(np.unique(train_label))
    pred = OWA_decision(mass, Class_num=K)

    correct = np.sum(pred == test_label)
    total = len(test_label)

    print(f"  {'-'*50}")
    print(f"  最优参数: beta={best_params['beta']:.1f}, alpha={best_params['alpha']:.1f}, delta={best_params['delta']:d}")
    print(f"  最优准确率: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"  正确/总数: {correct}/{total}")
    print(f"  真实标签: {test_label}")
    print(f"  预测标签: {pred}")
    print(f"  错误位置: {np.where(pred != test_label)[0]}")

    return best_acc, best_params


# ====================== 加载多个数据集（更多样本） ======================
def load_datasets():
    datasets = []

    # 1. Iris — 150 样本, 4 特征, 3 类
    iris = load_iris()
    datasets.append(("Iris", iris.data, iris.target))

    # 2. Wine — 178 样本, 13 特征, 3 类
    wine = load_wine()
    datasets.append(("Wine", wine.data, wine.target))

    # 3. Breast Cancer — 569 样本, 30 特征, 2 类
    bc = load_breast_cancer()
    datasets.append(("Breast Cancer", bc.data, bc.target))

    # 4. Digits — 1797 样本, 64 特征, 10 类（取前5类增加测试样本量）
    digits = load_digits()
    mask = digits.target < 5
    datasets.append(("Digits (0-4)", digits.data[mask], digits.target[mask]))

    # 5. 心脏病 UCI Heart Disease — 303 样本, 13 特征, 2 类
    try:
        heart = fetch_ucirepo(id=45)
        Xh = heart.data.features.values
        yh = heart.data.targets.values.ravel()
        # 二值化 (1-4 -> 1)
        yh_bin = (yh > 0).astype(int)
        datasets.append(("Heart Disease", Xh, yh_bin))
    except Exception as e:
        print(f"  跳过 Heart Disease (UCI 45): {e}")

    # 6. 糖尿病 Pima Indians — 768 样本, 8 特征, 2 类
    try:
        pima = fetch_ucirepo(id=891)
        Xp = pima.data.features.values
        yp = pima.data.targets.values.ravel()
        datasets.append(("Pima Diabetes", Xp, yp))
    except Exception as e:
        print(f"  跳过 Pima Diabetes (UCI 891): {e}")

    # 7. 种子数据集 Seeds — 210 样本, 7 特征, 3 类
    try:
        seeds = fetch_ucirepo(id=236)
        Xs = seeds.data.features.values
        ys = seeds.data.targets.values.ravel()
        datasets.append(("Seeds", Xs, ys))
    except Exception as e:
        print(f"  跳过 Seeds (UCI 236): {e}")

    return datasets


# ====================== 网格搜索最佳通用超参数 ======================
def grid_search_all(datasets):
    print(f"\n{'#'*60}")
    print(f"  全局超参数网格搜索（跨数据集平均）")
    print(f"{'#'*60}")

    beta_list = [1.5, 2, 3]
    alpha_list = [0.5, 1, 2]
    delta_list = [5, 10, 20]

    results = {}
    for beta in beta_list:
        for alpha in alpha_list:
            for delta in delta_list:
                accs = []
                for name, X, y in datasets:
                    try:
                        scaler = StandardScaler()
                        Xs = scaler.fit_transform(X)
                        le = LabelEncoder()
                        ye = le.fit_transform(y)
                        X_tr, X_te, y_tr, y_te = train_test_split(
                            Xs, ye, test_size=0.3, random_state=42, stratify=ye
                        )
                        mass = ECMBBA(X_tr, y_tr, X_te, beta, alpha, delta)
                        K = len(np.unique(y_tr))
                        pred = OWA_decision(mass, Class_num=K)
                        accs.append(np.mean(pred == y_te))
                    except Exception as e:
                        accs.append(0)

                mean_acc = np.mean(accs)
                results[(beta, alpha, delta)] = mean_acc

    # 排序显示
    sorted_results = sorted(results.items(), key=lambda x: -x[1])
    print(f"\n  {'beta':>5} {'alpha':>5} {'delta':>5} {'平均准确率':>10}")
    print(f"  {'-'*30}")
    for (b, a, d), acc in sorted_results:
        print(f"  {b:5.1f} {a:5.1f} {d:5d} {acc:10.4f}")

    best = sorted_results[0]
    print(f"\n  最佳超参数组合: beta={best[0][0]:.1f}, alpha={best[0][1]:.1f}, delta={best[0][2]:d}")
    print(f"  平均准确率: {best[1]:.4f}")
    return best


# ====================== 主程序 ======================
if __name__ == "__main__":
    np.random.seed(42)
    print("="*60)
    print("  ECMBBAYWH 多数据集测试")
    print("  测试目的: 验证算法在不同规模数据集上的分类性能")
    print("="*60)

    # 加载数据集
    print("\n>> 加载数据集...")
    datasets = load_datasets()
    print(f"\n>> 共加载 {len(datasets)} 个数据集，总样本数: {sum(X.shape[0] for _, X, _ in datasets)}")

    # 逐个数据集评估
    all_results = []
    for name, X, y in datasets:
        acc, params = evaluate(name, X, y, test_size=0.3)
        all_results.append((name, acc, params, X.shape[0], X.shape[1], len(np.unique(y))))

    # 汇总
    print(f"\n\n{'='*60}")
    print(f"  测试结果汇总")
    print(f"{'='*60}")
    print(f"  {'数据集':<18} {'样本数':>6} {'特征数':>6} {'类别数':>6} {'最优准确率':>10} {'最优参数':>18}")
    print(f"  {'-'*66}")
    for name, acc, params, n, f, k in all_results:
        param_str = f"{params['beta']:.1f},{params['alpha']:.1f},{params['delta']}"
        print(f"  {name:<18} {n:>6} {f:>6} {k:>6} {acc:>10.4f} {param_str:>18}")
    print(f"{'='*60}")

    # 全局网格搜索
    best_global = grid_search_all(datasets)

    print(f"\n>> 测试完成！")
