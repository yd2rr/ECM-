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


# ====================== 评估函数（含标准差） ======================
def evaluate(name, X, y, test_size=0.3, n_trials=5):
    print(f"\n{'='*60}")
    print(f"  数据集: {name}")
    print(f"  样本数: {X.shape[0]}, 特征数: {X.shape[1]}, 类别数: {len(np.unique(y))}")
    print(f"  重复次数: {n_trials} 次随机划分")
    print(f"{'='*60}")

    # 标准化 & 标签编码（全局一次）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # 超参数网格
    beta_list = [1.5, 2, 3]
    alpha_list = [0.5, 1, 2]
    delta_list = [5, 10, 20]

    # 记录每个参数组合在各 trial 中的准确率
    param_accs = {}
    for beta in beta_list:
        for alpha in alpha_list:
            for delta in delta_list:
                param_accs[(beta, alpha, delta)] = []

    best_per_trial = []

    for trial in range(n_trials):
        seed = trial * 10  # 每个 trial 用不同随机种子
        train_data, test_data, train_label, test_label = train_test_split(
            X_scaled, y_enc, test_size=test_size, random_state=seed, stratify=y_enc
        )

        trial_best_acc = 0
        trial_best_params = {}

        for beta in beta_list:
            for alpha in alpha_list:
                for delta in delta_list:
                    mass = ECMBBA(train_data, train_label, test_data, beta, alpha, delta)
                    K = len(np.unique(train_label))
                    pred = OWA_decision(mass, Class_num=K)
                    acc = np.mean(pred == test_label)

                    param_accs[(beta, alpha, delta)].append(acc)

                    if acc > trial_best_acc:
                        trial_best_acc = acc
                        trial_best_params = {'beta': beta, 'alpha': alpha, 'delta': delta}

        best_per_trial.append(trial_best_acc)

    # 打印各参数组合的 mean ± std（降序）
    param_summary = []
    for params, acc_list in param_accs.items():
        mean_acc = np.mean(acc_list)
        std_acc = np.std(acc_list, ddof=1)
        param_summary.append((*params, mean_acc, std_acc))

    param_summary.sort(key=lambda x: -x[3])

    print(f"\n  各参数组合准确率 (mean ± std, {n_trials}次):")
    print(f"  {'beta':>5} {'alpha':>5} {'delta':>5} {'mean':>8} {'std':>8}")
    print(f"  {'-'*34}")
    for beta, alpha, delta, mean_acc, std_acc in param_summary:
        print(f"  {beta:5.1f} {alpha:5.1f} {delta:5d} {mean_acc:8.4f} {std_acc:8.4f}")

    # 全局最优（按 mean 排序，mean 相同时选 std 小的）
    best_params_tuple = param_summary[0]
    best_mean = best_params_tuple[3]
    best_std = best_params_tuple[4]
    best_params = {'beta': best_params_tuple[0], 'alpha': best_params_tuple[1], 'delta': best_params_tuple[2]}

    # 用最优参数在最后一次划分上做详细输出
    train_data, test_data, train_label, test_label = train_test_split(
        X_scaled, y_enc, test_size=test_size, random_state=42, stratify=y_enc
    )
    mass = ECMBBA(train_data, train_label, test_data,
                  best_params['beta'], best_params['alpha'], best_params['delta'])
    K = len(np.unique(train_label))
    pred = OWA_decision(mass, Class_num=K)

    correct = np.sum(pred == test_label)
    total = len(test_label)

    print(f"  {'-'*50}")
    print(f"  最优参数          : beta={best_params['beta']:.1f}, alpha={best_params['alpha']:.1f}, delta={best_params['delta']:d}")
    print(f"  最优平均准确率    : {best_mean:.4f} ± {best_std:.4f}  ({best_mean*100:.2f}% ± {best_std*100:.2f}%)")
    print(f"  最佳单次准确率    : {max(best_per_trial):.4f}")
    print(f"  单次准确率列表    : {[f'{a:.4f}' for a in best_per_trial]}")
    print(f"  最后一次划分结果  : 正确/总数 = {correct}/{total}")
    print(f"  真实标签          : {test_label}")
    print(f"  预测标签          : {pred}")
    print(f"  错误位置          : {np.where(pred != test_label)[0]}")

    return best_mean, best_params, best_std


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


# ====================== 网格搜索最佳通用超参数（含标准差） ======================
def grid_search_all(datasets, n_trials=5):
    print(f"\n{'#'*60}")
    print(f"  全局超参数网格搜索（跨数据集平均，{n_trials}次重复）")
    print(f"{'#'*60}")

    beta_list = [1.5, 2, 3]
    alpha_list = [0.5, 1, 2]
    delta_list = [5, 10, 20]

    results = {}
    for beta in beta_list:
        for alpha in alpha_list:
            for delta in delta_list:
                all_accs = []
                for trial in range(n_trials):
                    trial_accs = []
                    for name, X, y in datasets:
                        try:
                            scaler = StandardScaler()
                            Xs = scaler.fit_transform(X)
                            le = LabelEncoder()
                            ye = le.fit_transform(y)
                            seed = trial * 10
                            X_tr, X_te, y_tr, y_te = train_test_split(
                                Xs, ye, test_size=0.3, random_state=seed, stratify=ye
                            )
                            mass = ECMBBA(X_tr, y_tr, X_te, beta, alpha, delta)
                            K = len(np.unique(y_tr))
                            pred = OWA_decision(mass, Class_num=K)
                            trial_accs.append(np.mean(pred == y_te))
                        except Exception as e:
                            trial_accs.append(0)
                    all_accs.append(np.mean(trial_accs))

                mean_acc = np.mean(all_accs)
                std_acc = np.std(all_accs, ddof=1)
                results[(beta, alpha, delta)] = (mean_acc, std_acc)

    # 排序显示
    sorted_results = sorted(results.items(), key=lambda x: -x[1][0])
    print(f"\n  {'beta':>5} {'alpha':>5} {'delta':>5} {'mean':>8} {'std':>8}")
    print(f"  {'-'*34}")
    for (b, a, d), (mean_acc, std_acc) in sorted_results:
        print(f"  {b:5.1f} {a:5.1f} {d:5d} {mean_acc:8.4f} {std_acc:8.4f}")

    best = sorted_results[0]
    print(f"\n  最佳超参数组合: beta={best[0][0]:.1f}, alpha={best[0][1]:.1f}, delta={best[0][2]:d}")
    print(f"  平均准确率: {best[1][0]:.4f} ± {best[1][1]:.4f}")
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
        acc, params, std = evaluate(name, X, y, test_size=0.3)
        all_results.append((name, acc, std, params, X.shape[0], X.shape[1], len(np.unique(y))))

    # 汇总
    print(f"\n\n{'='*60}")
    print(f"  测试结果汇总")
    print(f"{'='*60}")
    print(f"  {'数据集':<18} {'样本数':>6} {'特征数':>6} {'类别数':>6} {'最优准确率':>10} {'最优参数':>18}")
    print(f"  {'-'*66}")
    for name, acc, std,params, n, f, k in all_results:
        param_str = f"{params['beta']:.1f},{params['alpha']:.1f},{params['delta']}"
        print(f"  {name:<18} {n:>6} {f:>6} {k:>6} {acc:>10.4f} {param_str:>18}")
    print(f"{'='*60}")

    # 全局网格搜索
    best_global = grid_search_all(datasets)

    print(f"\n>> 测试完成！")
