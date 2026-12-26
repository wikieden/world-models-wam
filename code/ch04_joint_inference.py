"""第 4 章 · 联合推理：少走几步会丢什么、真实观测怎么止住误差、接缝怎么磨平。

讲义：cis6280-world-models/notes/lessons/04-joint-inference.md；运行：uv run python ch04_joint_inference.py
一维玩具（编的）：干净数据服从 N(0.2, 0.1²)，这时最优速度有公式，不用训练网络。
"""

import numpy as np

M, S = 0.2, 0.1


def best_velocity(x: np.ndarray, tau: float) -> np.ndarray:
    """数据是高斯时，网络能学到的最好答案 E[ε − x0 | x_τ]。"""
    var = (1 - tau) ** 2 * S**2 + tau**2
    x0 = M + (1 - tau) * S**2 / var * (x - (1 - tau) * M)
    eps = tau / var * (x - (1 - tau) * M)
    return eps - x0


def denoise(x: np.ndarray, steps: int) -> np.ndarray:
    """从 τ=1 走到 τ=0：每步 x ← x − Δτ·u。"""
    grid = np.linspace(1, 0, steps + 1)
    for t, t_next in zip(grid[:-1], grid[1:]):
        x = x - (t - t_next) * best_velocity(x, t)
    return x


def rollout_error(blocks: int, gain: float, bias: float, reanchor: bool) -> list[float]:
    """每块预测多 bias 的误差，并把上一块的误差放大 gain 倍；换成真实观测就把误差清零。"""
    err, out = 0.0, []
    for _ in range(blocks):
        err = gain * err + bias
        out.append(round(err, 3))
        if reanchor:
            err = 0.0
    return out


def savgol(x: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    """Savitzky-Golay：每个点附近拟合一条二次曲线，取曲线在中心的值。"""
    half = window // 2
    t = np.arange(-half, half + 1)
    weights = np.linalg.pinv(np.vander(t, order + 1, increasing=True))[0]
    return np.convolve(np.pad(x, half, mode="edge"), weights[::-1], mode="valid")


def main() -> None:
    print("\n第一、二步 走几步够用：目标是均值 0.2、标准差 0.1")
    noise = np.random.default_rng(0).normal(size=100_000)
    for n in (1, 4, 16):
        y = denoise(noise, n)
        print(f"{n:>2} 步 → 均值 {y.mean():.3f}  标准差 {y.std():.3f}")
    print("\n第二步 延迟：5.7 s → 150 ms")
    print("加速", round(5.7 / 0.15), "倍；7 Hz 每次", round(1000 / 7), "ms；50 Hz 每次", round(1000 / 50), "ms")
    print("\n第四步 误差累积（编的：每块新增 0.02，旧误差放大 1.3 倍）")
    print("一直用预测帧", rollout_error(8, 1.3, 0.02, reanchor=False))
    print("每块换真实帧", rollout_error(8, 1.3, 0.02, reanchor=True))
    print("\n第五步 接缝平滑：两块动作在接缝处跳了 0.2")
    a = np.concatenate([np.linspace(0, 0.5, 10), np.linspace(0.7, 1.0, 10)])
    print("最大跳变 原来", round(np.abs(np.diff(a)).max(), 3), " 平滑后", round(np.abs(np.diff(savgol(a))).max(), 3))


if __name__ == "__main__":
    main()
