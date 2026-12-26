"""第 3 章 · 联合训练：一个样本的 loss、动作为什么要加权、块长怎么对齐。

讲义：cis6280-world-models/notes/lessons/03-joint-training.md；运行：uv run python ch03_joint_training.py
token 数是编的整数；48 步、30 Hz、2 个 latent 帧来自 DreamZero（见讲义第五步）。
"""

import numpy as np


def fm_sample(x0: float, eps: float, tau: float) -> tuple[float, float]:
    """混出带噪样本，以及网络该预测的速度 ε − x0。"""
    return (1 - tau) * x0 + tau * eps, eps - x0


def action_share(n_video: int, n_action: int, lam_a: float = 1.0) -> float:
    """每个 token 误差差不多时，动作占总 loss 的比例。"""
    return lam_a * n_action / (n_video + lam_a * n_action)


def joint_loss(err_v: np.ndarray, err_a: np.ndarray, lam_a: float, has_action: bool) -> float:
    """两个模态的平方误差加权求和；没有动作标签的样本只算视频。"""
    return float((err_v**2).sum() + (lam_a * (err_a**2).sum() if has_action else 0.0))


def shared_step(n_video: int, n_action: int, lam_a: float, want_v: float, want_a: float) -> float:
    """视频和动作共享一个参数 w，各自想要的值不同：加权最小二乘的解会偏向谁。"""
    w_v, w_a = n_video, lam_a * n_action
    return (w_v * want_v + w_a * want_a) / (w_v + w_a)


def chunk_seconds(steps: int, hz: float) -> float:
    """一个动作块的时长 = 步数 ÷ 控制频率。"""
    return steps / hz


def main() -> None:
    print("\n第一步 一个样本：x0=0.2, ε=1.0, τ=0.3")
    x, v = fm_sample(0.2, 1.0, 0.3)
    print("带噪样本", round(x, 2), " 目标速度", round(v, 2), " 猜 0.7 的 loss", round((0.7 - v) ** 2, 4))
    print("\n第三步 视频 3000 个 token、动作 32 个：动作占 loss 多少")
    for lam in (1, 10):
        print(f"λa={lam:<3} 动作占比 {action_share(3000, 32, lam):.2%}")
    print("\n第三步 共享参数会听谁的：视频想要 0，动作想要 1")
    for lam in (1, 10):
        print(f"λa={lam:<3} 学出来 {shared_step(3000, 32, lam, 0.0, 1.0):.3f}")
    print("\n第四步 混合 batch：同样的误差，有没有动作标签")
    ev, ea = np.full(4, 0.1), np.full(2, 0.3)
    for name, flag in [("机器人样本", True), ("人类视频", False)]:
        print(name, round(joint_loss(ev, ea, 10, flag), 2))
    print("\n第五步 块长对齐：48 步 @ 30 Hz 正好 2 个 latent 帧")
    sec_per_latent = chunk_seconds(48, 30) / 2
    for hz in (30, 15):
        s = chunk_seconds(48, hz)
        print(f"{hz} Hz → {s} 秒 = {s / sec_per_latent:.0f} 个 latent 帧")


if __name__ == "__main__":
    main()
