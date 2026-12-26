"""第 6 章 · 慢想象快动作：复用视频的 K/V，结果一样、计算少很多。

讲义：cis6280-world-models/notes/lessons/06-slow-fast.md；运行：uv run python ch06_slow_fast.py
4000 / 32 个 token 是编的；24.17 Hz、4.59 倍来自 AHA-WAM 摘要。单头注意力、随机权重，只看机制。
"""

import numpy as np


def cost(joint: int, cached: int, n_video: int = 4000, n_action: int = 32) -> int:
    """粗算：joint 重算全部 token，cached 只重算动作 token。"""
    return joint * (n_video + n_action) + cached * n_action


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """单头注意力 softmax(QKᵀ/√d)V。"""
    s = q @ k.T / np.sqrt(q.shape[1])
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True) @ v


class Block:
    """一层注意力；video 的 K/V 算过一次就存下来。"""

    def __init__(self, d: int, rng: np.random.Generator):
        self.wq, self.wk, self.wv = rng.normal(size=(3, d, d)) / np.sqrt(d)
        self.cache = None
        self.projected = 0  # 数一数算了多少个 token 的 K/V

    def action_out(self, video: np.ndarray, action: np.ndarray, reuse: bool) -> np.ndarray:
        """动作 token 当 Query，看视频和动作的 K/V。"""
        if not (reuse and self.cache):
            self.cache = (video @ self.wk, video @ self.wv)
            self.projected += len(video)
        self.projected += len(action)
        k = np.concatenate([self.cache[0], action @ self.wk])
        v = np.concatenate([self.cache[1], action @ self.wv])
        return attend(action @ self.wq, k, v)


def main() -> None:
    print("\n第二步 核对 AHA-WAM 的数字")
    print(
        "24.17 Hz →", round(1000 / 24.17, 1), "ms；× 4.59 =", round(1000 / 24.17 * 4.59), "ms（Fast-WAM 报告约 190 ms）"
    )
    print("\n第三步 视频没变时，复用 K/V 和重算的结果一样")
    rng = np.random.default_rng(0)
    video, a0, a1 = rng.normal(size=(400, 16)), rng.normal(size=(8, 16)), rng.normal(size=(8, 16))
    full, fast = Block(16, np.random.default_rng(1)), Block(16, np.random.default_rng(1))
    for a, reuse in [(a0, False), (a1, True)]:
        gap = np.abs(full.action_out(video, a, reuse=False) - fast.action_out(video, a, reuse=reuse)).max()
        print("cached" if reuse else "joint ", "最大差", gap)
    print("算过 K/V 的 token：每次重算", full.projected, " 复用", fast.projected)
    print("\n第四步 粗算代价（相对 4v4a）")
    base = cost(4, 0)
    for name, j, c in [("4v4a", 4, 0), ("2v4a", 2, 2), ("1v2a", 1, 1)]:
        print(name, cost(j, c), f"{cost(j, c) / base:.0%}")


if __name__ == "__main__":
    main()
