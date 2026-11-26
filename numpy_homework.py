import numpy as np
import argparse


def angle_deg(a, b):
    """NP-E3: 两个同形一维向量的夹角，单位为度。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a 和 b 必须是同形的一维向量")
    a_length = np.linalg.norm(a)
    b_length = np.linalg.norm(b)
    if a_length == 0 or b_length == 0:
        raise ValueError("零向量没有夹角")
    cosine = (a @ b) / (a_length * b_length)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def unit_vector(a):
    """NP-E5: 返回新的单位向量，不改变 a。"""
    a = np.asarray(a, dtype=float)
    length = np.linalg.norm(a)
    if length == 0:
        raise ValueError("零向量无法归一化")
    return a / length


def _cosine_rows(query, rows):
    """逐行计算余弦相似度，零向量行保留 NaN。"""
    query = np.asarray(query, dtype=float)
    rows = np.asarray(rows, dtype=float)
    if query.ndim != 1 or rows.ndim != 2 or rows.shape[1] != query.size:
        raise ValueError("矩阵的列数必须等于一维查询向量的长度")
    query_length = np.linalg.norm(query)
    if query_length == 0:
        raise ValueError("查询向量不能为零")
    row_lengths = np.linalg.norm(rows, axis=1)
    cosine = np.full(rows.shape[0], np.nan)
    np.divide(rows @ query, row_lengths * query_length, out=cosine, where=row_lengths != 0)
    return np.clip(cosine, -1.0, 1.0)


def angles_to(query, X):
    """NP-M1: 批量求夹角，保留输入行顺序。"""
    return np.degrees(np.arccos(_cosine_rows(query, X)))


def top_k_cosine(query, gallery, k):
    """NP-M2: 返回相似度最高的 k 个原始行索引及其分数。"""
    scores = _cosine_rows(query, gallery)
    valid = np.flatnonzero(~np.isnan(scores))
    if (
        not isinstance(k, (int, np.integer))
        or isinstance(k, bool)
        or not 1 <= k <= valid.size
    ):
        raise ValueError("k 必须是正整数且不超过有效行数")
    order = np.argsort(-scores[valid], kind="stable")
    indices = valid[order[:k]]
    return indices, scores[indices]


def show(label, value):
    array = np.asarray(value)
    print(f"{label} (shape={array.shape}):\n{np.array2string(array)}")


def exercise_e1():
    A = np.array([[0.20, -0.50, 1.10, 0.40],
                  [0.80, 0.30, -0.70, 0.60],
                  [-0.40, 0.90, 0.10, -0.20]])
    print(f"A: ndim={A.ndim}, shape={A.shape}, size={A.size}")
    show("第 2 行", A[1])  # 整数索引移除行轴。
    show("最后 2 列", A[:, -2:])
    B = A.copy()
    B[B < 0] = 0
    show("B", B)
    show("A", A)
    # 边界：没有负值时，掩码不选中任何元素。


def exercise_e2():
    a = np.array([0.80, -0.60, 0.70])
    b = np.array([-0.20, 0.90, 0.40])
    show("a * b", a * b)
    show("a @ b", a @ b)  # 两个一维输入的点乘结果为标量。
    lengths = np.array([np.sqrt((a * a).sum()), np.sqrt((b * b).sum())])
    print("欧氏长度 [a, b]", lengths)
    print("np.linalg.norm 核对", np.allclose(lengths, [np.linalg.norm(a), np.linalg.norm(b)]))
    # 边界：零向量的长度和它与任意同维向量的点乘均为 0。


def exercise_e3():
    a = np.array([1.00, -1.00])
    b = np.array([1.00, 0.00])
    print(f"夹角 {angle_deg(a, b):.6f} 度")
    # 边界：反向向量为 180 度，零向量触发 ValueError。


def exercise_e4():
    p = np.array([-0.50, 1.20, 2.00])
    q = np.array([0.80, -0.40, 1.10])
    diff = p - q
    show("p - q", diff)
    print(f"欧氏距离 {np.sqrt((diff * diff).sum()):.6f}")
    print(f"曼哈顿距离 {np.abs(diff).sum():.6f}")
    # 边界：p 与 q 重合时，两种距离均为 0。


def exercise_e5():
    a = np.array([-1.20, 0.40, 0.80])
    normalized = unit_vector(a)
    show("单位向量", normalized)
    print("单位长度核对", np.allclose(np.linalg.norm(normalized), 1.0))
    # 边界：零向量触发 ValueError。


def exercise_e6():
    A = np.array([[0.20, -0.50, 1.10],
                  [0.80, 0.40, -0.30]])
    show("列和", A.sum(axis=0))  # 沿行轴汇总，每列留下一个值。
    show("行均值", A.mean(axis=1))  # 沿列轴汇总，每行留下一个值。
    print(f"整体最大值 {A.max():.6f}")
    # 边界：只有一行时，行均值的 shape 仍为 (1,)。


def exercise_e7():
    X = np.array([[0.80, -0.60, 0.70],
                  [-0.40, 0.50, 0.20]])
    scale = np.array([1.50, 0.50, -1.00])
    bias = np.array([-0.10, 0.20, 0.30])
    # scale 和 bias 对齐 X 的末轴，每一行共用同一组参数。
    Y = X * scale + bias
    show("Y", Y)
    # 边界：若 X 的某项为 0，该位置输出对应的 bias。


def exercise_e8():
    a = np.array([[[0.20, -0.40], [0.70, 0.10]],
                  [[0.30, 0.80], [-0.20, 0.50]],
                  [[-0.10, 0.60], [0.40, -0.30]]])
    b = a + 0.10
    batch = np.stack((a, b), axis=0)
    print("BCHW shape", batch.shape)
    show("蓝色通道", batch[:, 2])
    print("BHWC shape", batch.transpose(0, 2, 3, 1).shape)
    # 边界：单张图像也可用 np.stack((a,), axis=0) 保留批次轴。


def exercise_m1():
    query = np.array([0.60, -0.80, 0.00])
    X = np.array([[0.30, -0.40, 0.00],
                  [-0.60, 0.80, 0.00],
                  [0.80, 0.60, 0.00],
                  [0.00, 0.00, 0.00]])
    show("各行夹角（度）", angles_to(query, X))
    # 边界：X 的零向量行返回 NaN，零查询触发 ValueError。


def exercise_m2():
    query = np.array([0.60, -0.80, 0.00])
    gallery = np.array([[0.60, -0.80, 0.00],
                        [0.30, -0.40, 0.00],
                        [0.80, 0.60, 0.00],
                        [-0.60, 0.80, 0.00],
                        [0.00, 0.00, 0.00]])
    ids = np.array(["img_a", "img_b", "img_c", "img_d", "img_zero"])
    indices, scores = top_k_cosine(query, gallery, 3)
    show("索引", indices)
    show("相似度", scores)
    show("选中 ID", ids[indices])
    # 边界：若 k=5，只有 4 个有效行，因此触发 ValueError。


def exercise_m3():
    A = np.array([[0.20, -0.40],
                  [0.80, 0.30],
                  [-0.50, 0.70]])
    B = np.array([[0.10, 0.20],
                  [-0.60, -0.20]])
    # (3,1,2) 与 (1,2,2) 广播为 (3,2,2)，末轴仍是坐标。
    diff = A[:, None, :] - B[None, :, :]
    distances = np.sqrt((diff * diff).sum(axis=-1))
    show("D", distances)
    show("最近 B 行索引", distances.argmin(axis=1))
    # 边界：若 B 只有一行，则每个最近邻索引都是 0。


def exercise_m4():
    X = np.array([[0.80, -0.60, 0.70],
                  [-0.40, -0.50, 0.90]])
    W1 = np.array([[-0.10, 0.20, -0.80],
                   [0.30, -0.50, 0.10]])
    b1 = np.array([-0.15, 0.05])
    W2 = np.array([[0.20, -0.60],
                   [-0.80, 0.52]])
    b2 = np.array([0.10, -0.20])
    Z = X @ W1.T + b1
    H = np.maximum(Z, 0.0)
    Y = H @ W2.T + b2
    show("Z", Z)
    show("H", H)
    show("Y", Y)
    # 边界：若某行 Z 全部小于等于 0，该行 Y 等于 b2。


def main():
    exercises = {
        "NP-E1": exercise_e1, "NP-E2": exercise_e2, "NP-E3": exercise_e3,
        "NP-E4": exercise_e4, "NP-E5": exercise_e5, "NP-E6": exercise_e6,
        "NP-E7": exercise_e7, "NP-E8": exercise_e8, "NP-M1": exercise_m1,
        "NP-M2": exercise_m2, "NP-M3": exercise_m3, "NP-M4": exercise_m4,
    }
    parser = argparse.ArgumentParser(description="运行 PDF 中的 NumPy 数值练习")
    parser.add_argument("exercise", nargs="?", default="all", choices=("all", *exercises))
    args = parser.parse_args()
    np.set_printoptions(formatter={"float_kind": lambda value: f"{value:.6f}"})
    selected = exercises if args.exercise == "all" else (args.exercise,)
    for name in selected:
        print(f"\n{name}")
        exercises[name]()


if __name__ == "__main__":
    main()
