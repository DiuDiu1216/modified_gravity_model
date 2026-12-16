import numpy as np
import pandas as pd

# ===================== 1. 输入数据 =====================
# 节点名称（城市/省份）
nodes = ["A", "B", "C", "D", "E"]

# C: 碳排放, P: 人口, G: GDP
df = pd.DataFrame({
    "C": [120, 80, 150, 90, 110],
    "P": [800, 600, 1000, 500, 700],
    "G": [5000, 3000, 7000, 2500, 4500],
}, index=nodes)

# 人均GDP：g = G / P
df["g"] = df["G"] / df["P"]

# 地理距离矩阵 d_ij（单位：km，对称，对角为0）
d = np.array([
    [0,   120, 300, 450, 200],
    [120, 0,   250, 380, 180],
    [300, 250, 0,   200, 350],
    [450, 380, 200, 0,   280],
    [200, 180, 350, 280, 0],
], dtype=float)

# 取出数组
C = df["C"].values.astype(float)
P = df["P"].values.astype(float)
G = df["G"].values.astype(float)
g = df["g"].values.astype(float)

n = len(nodes)
F = np.zeros((n, n), dtype=float)

# ===================== 2. 修正引力模型 =====================
# F_ij = r_ij * (G_i P_i C_i)^(1/3) * (G_j P_j C_j)^(1/3) / [d_ij / (g_i - g_j)]^2
# r_ij = C_i / (C_i + C_j)

eps = 1e-8  # 防止 g_i == g_j 时分母为0

for i in range(n):
    for j in range(n):
        if i == j:
            F[i, j] = 0.0
            continue

        # 引力系数 r_ij
        r_ij = C[i] / (C[i] + C[j])

        # 质量因子
        mass_i = np.cbrt(G[i] * P[i] * C[i])
        mass_j = np.cbrt(G[j] * P[j] * C[j])

        # 经济地理距离分母项
        delta_g = g[i] - g[j]
        if abs(delta_g) < eps:
            delta_g = eps if delta_g >= 0 else -eps

        D = d[i, j] / delta_g

        # 修正引力
        F[i, j] = r_ij * mass_i * mass_j / (D ** 2)

# ===================== 3. 输出引力矩阵 =====================
F_df = pd.DataFrame(F, index=nodes, columns=nodes)

print("修正引力矩阵 F：")
print(F_df.round(4))

# 保存为 Excel / CSV
# F_df.to_excel("gravity_matrix.xlsx")
# F_df.to_csv("gravity_matrix.csv", encoding="utf-8-sig")