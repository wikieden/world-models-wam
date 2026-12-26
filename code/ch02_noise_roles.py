"""第 2 章 · 挖空哪里就当什么角色：一个联合分布，四种问法。

讲义：cis6280-world-models/notes/lessons/02-noise-roles.md；运行：uv run python ch02_noise_roles.py
玩具设定（编的）：动作 a ~ N(1, 0.5²)，未来位移 y = a + 小扰动 N(0, 0.1²)。联合高斯的条件分布有公式，不用训练网络。
"""

import numpy as np

MEAN = np.array([1.0, 1.0])  # [未来 y, 动作 a]
COV = np.array([[0.5**2 + 0.1**2, 0.5**2], [0.5**2, 0.5**2]])


def add_noise(x0: float, eps: float, tau: float) -> float:
    """x_τ = (1−τ)x0 + τε：τ=0 是已知条件，τ=1 是要生成的题目。"""
    return (1 - tau) * x0 + tau * eps


def role(tau_v: float, tau_a: float | None) -> str:
    """看两个噪声旋钮，判断模型在当什么角色；动作缺失记 None。"""
    if tau_a is None:
        return "纯视频预测"
    if tau_v > 0 and tau_a == 0:
        return "世界模型"
    if tau_v == 0 and tau_a > 0:
        return "逆动力学 IDM"
    return "policy / WAM"


def ask(known: int, value: float) -> tuple[float, float]:
    """已知其中一个（0 = 未来，1 = 动作），问另一个：返回条件均值和标准差。"""
    other = 1 - known
    gain = COV[other, known] / COV[known, known]
    var = COV[other, other] - gain * COV[known, other]
    return float(MEAN[other] + gain * (value - MEAN[known])), float(np.sqrt(var))


def main() -> None:
    print("\n第二步 噪声等级：x0=0.2, ε=1.0")
    for tau in (0, 0.3, 1):
        print(f"τ={tau} → {add_noise(0.2, 1.0, tau):.2f}")
    print("\n第三步 四种配置，四种角色")
    for tv, ta in [(1, 0), (0, 1), (1, 1), (1, None)]:
        print(f"视频 τ={tv}  动作 τ={ta} → {role(tv, ta)}")
    print("\n第三步 同一个联合分布，换个地方挖空")
    print("世界模型：给动作 1.5，未来 = %.2f ± %.2f" % ask(known=1, value=1.5))
    print("逆动力学：给未来 1.5，动作 = %.2f ± %.2f" % ask(known=0, value=1.5))
    y, a = np.random.default_rng(0).multivariate_normal(MEAN, COV, size=5).T
    print("policy：两个都生成，动作", a.round(2), " 未来", y.round(2))
    print("纯视频预测：动作不给也不问，未来 = %.2f ± %.2f" % (MEAN[0], np.sqrt(COV[0, 0])))
    print("\n第四步 没有动作的视频能学到什么：只看 y，也能把它的分布学出来")
    videos = np.random.default_rng(1).multivariate_normal(MEAN, COV, size=5000)[:, 0]
    print("5000 段无动作视频估出的未来：%.2f ± %.2f" % (videos.mean(), videos.std()))


if __name__ == "__main__":
    main()
