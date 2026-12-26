"""第 12 章 · 看榜单：误差线、两个分数能不能分开、MoE 的两种参数量。

讲义：cis6280-world-models/notes/lessons/12-landscape-2026.md；运行：uv run python ch12_landscape_2026.py
46.2% / 1200 回合来自 RoboLab-120；FLUX 3 Action 也按 1200 回合算是讲义里的假设。MoE 的层尺寸是编的。
"""

import numpy as np


def se(p: float, n: int) -> float:
    """成功率的标准误 √(p(1−p)/n)。"""
    return float(np.sqrt(p * (1 - p) / n))


def diff_se(p1: float, n1: int, p2: float, n2: int) -> float:
    """两个分数之差的标准误：平方相加再开方。"""
    return float(np.hypot(se(p1, n1), se(p2, n2)))


def lucky_gap(p: float, n: int, gap: float, runs: int, rng: np.random.Generator) -> float:
    """两个一样强的模型各跑 n 回合，分数差至少 gap 的概率。"""
    a, b = rng.binomial(n, p, size=(2, runs)) / n
    return float((np.abs(a - b) >= gap).mean())


def moe_params(d: int, hidden: int, experts: int, top_k: int) -> tuple[int, int]:
    """一层 MoE 前馈：总参数，以及每个 token 真正用到的参数。"""
    one = 2 * d * hidden
    return experts * one, top_k * one


def main() -> None:
    print("\n第二步 MoE：总参数和激活参数（8 个专家，每个 token 选 2 个）")
    total, active = moe_params(1024, 4096, 8, 2)
    print("总", total, " 激活", active, f" 只用到 {active / total:.0%}")
    print("\n第三步 Praxis-1：46.2%，1200 回合")
    s = se(0.462, 1200)
    print("标准误", round(s, 4), f" 95% 区间 ±{1.96 * s:.1%}")
    print("\n第三步 和 42.5% 的模型比（假设也是 1200 回合）")
    d = diff_se(0.462, 1200, 0.425, 1200)
    print("差", round(0.462 - 0.425, 3), " 差的标准误", round(d, 4), f" 95% 区间 ±{1.96 * d:.1%}")
    print("\n第三步 换个角度：两个一样强（都是 44%）的模型，光靠运气差出 3.7 个点的概率")
    print(f"{lucky_gap(0.44, 1200, 0.037, 200_000, np.random.default_rng(0)):.1%}")


if __name__ == "__main__":
    main()
