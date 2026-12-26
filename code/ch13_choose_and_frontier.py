"""第 13 章 · 选型和前沿：把五个问题写成函数，再看"钻模型空子"是怎么发生的。

讲义：cis6280-world-models/notes/lessons/13-choose-and-frontier.md；运行：uv run python ch13_choose_and_frontier.py
钻空子的例子是编的：真实收益是一条抛物线，世界模型只在数据覆盖的范围里学得准。
"""

import numpy as np


def choose(output: str, has_reward_sim: bool, budget_hz: float, need_generalize: bool, human_video: bool) -> str:
    """按讲义第一步的顺序问：要什么输出 → 有没有奖励和模拟器 → 预算 → 泛化 → 数据。"""
    if output == "未来":
        return "世界模型（W4 为主）"
    if has_reward_sim:
        return "W1 / W2"
    if budget_hz >= 20:
        return "隐动作桥，或 VLA + P4" if human_video else "VLA（可加 P4）"
    if budget_hz < 1:
        return "W3 规划，或 P1"
    return "P3 联合生成" if need_generalize else "VLA，必要时加 RL"


def true_return(a: np.ndarray) -> np.ndarray:
    """真实世界：动作 1.0 最好，越用力越糟。"""
    return 1 - (a - 1) ** 2


def fit_world_model(seed: int, n: int = 30, degree: int = 5) -> np.poly1d:
    """世界模型：只见过 0 到 1.5 之间的动作，用多项式拟合收益。"""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1.5, n)
    return np.poly1d(np.polyfit(a, true_return(a) + rng.normal(0, 0.05, n), degree))


def exploit(model: np.poly1d, low: float, high: float) -> tuple[float, float, float]:
    """在模型里挑收益最高的动作：返回动作、模型以为的收益、真实收益。"""
    grid = np.linspace(low, high, 601)
    best = grid[np.argmax(model(grid))]
    return float(best), float(model(best)), float(true_return(best))


def main() -> None:
    print("\n第二步 讲义的例子：Orin 级算力、要高频、任务固定、人类视频多")
    print("→", choose("动作", False, 30, False, True))
    print("\n第三步 速查表里的另外三行")
    print("有模拟器和奖励     →", choose("动作", True, 50, False, False))
    print("通用操作、追求泛化 →", choose("动作", False, 7, True, True))
    print("目标图像、不怕慢   →", choose("动作", False, 0.06, False, False))
    print("\n第五步 钻空子：在模型里挑最好的动作，再拿到真实世界里试（换 20 批数据各训一个模型）")
    for name, hi in [("只在见过的范围里挑", 1.5), ("允许挑没见过的动作", 3.0)]:
        r = np.array([exploit(fit_world_model(s), 0, hi) for s in range(20)])
        fooled = (r[:, 1] - r[:, 2] > 0.5).sum()
        print(f"{name}：平均真实收益 {r[:, 2].mean():.2f}，20 个里被骗 {fooled} 个")
    print("被骗得最惨的一个：动作 %.2f  模型以为 %.2f  真实 %.2f" % tuple(max(r, key=lambda x: x[1] - x[2])))


if __name__ == "__main__":
    main()
