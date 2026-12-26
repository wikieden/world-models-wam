"""第 5 章 · 推理时要不要想象：用一个小回归问题复现 A / B / C 三组的对照。

讲义：cis6280-world-models/notes/lessons/05-imagine-or-not.md；运行：uv run python ch05_imagine_or_not.py
玩具（编的，不是 Fast-WAM 的实验）：40 维观测里只有 2 个方向决定未来和动作；无动作视频很多，带动作的样本很少。
"""

import numpy as np

DIM, HIDDEN = 40, 2


def make_world(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """真实规则：观测 → 2 个关键量 z → 未来画面和动作。"""
    return rng.normal(size=(HIDDEN, DIM)), rng.normal(size=(DIM, HIDDEN)), rng.normal(size=HIDDEN)


def sample(world, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """抽 n 条：观测、未来画面、动作（都带噪声）。"""
    p, f, w = world
    x = rng.normal(size=(n, DIM))
    z = x @ p.T
    return x, z @ f.T + rng.normal(0, 0.5, (n, DIM)), z @ w + rng.normal(0, 2.0, n)


def fit(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """岭回归。"""
    return np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)


def three_groups(seed: int, n_video: int = 2000, n_robot: int = 12) -> dict[str, float]:
    """同样 12 条带动作样本，三种用法在新数据上的相对误差（0 = 完美，1 = 瞎猜均值）。"""
    rng = np.random.default_rng(seed)
    world = make_world(rng)
    xv, yv, _ = sample(world, n_video, rng)
    xr, _, ar = sample(world, n_robot, rng)
    xt, _, at = sample(world, 2000, rng)
    forward = fit(xv, yv)  # 用大量无动作视频学"观测 → 未来"
    u, s, vt = np.linalg.svd(forward, full_matrices=False)
    enc = u[:, :HIDDEN]  # 学视频时顺带长出来的 2 维表示

    def future(x):  # 真的把未来画出来（40 维）
        return x @ enc @ np.diag(s[:HIDDEN]) @ vt[:HIDDEN]

    def err(pred):
        return float(((pred - at) ** 2).mean() / at.var())

    return {
        "A 训练学视频，推理也画": err(future(xt) @ fit(future(xr), ar)),
        "B 训练学视频，推理不画": err(xt @ enc @ fit(xr @ enc, ar)),
        "C 从没学过视频": err(xt @ fit(xr, ar)),
    }


def main() -> None:
    print("\n第二步 三组对照（20 个随机世界取平均，越小越好）")
    runs = [three_groups(s) for s in range(20)]
    for k in runs[0]:
        print(f"{k} → 相对误差 {np.mean([r[k] for r in runs]):.3f}")
    print("\n第二步 读表：每次只比差一个因素的两组")
    a, b, c = (np.mean([r[k] for r in runs]) for k in runs[0])
    print("A 比 B（推理时画不画）差", round(abs(a - b), 3), "；C 比 B（训练时学不学）差", round(c - b, 3))
    print("\n第五步 代价：A 每次要多算出", DIM, "个数的未来画面，但能拿出来检查；B 只有", HIDDEN, "个看不懂的数")


if __name__ == "__main__":
    main()
