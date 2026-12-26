"""第 11 章 · 四种用法：在线规划为什么慢，数一数世界模型被调用了几次。

讲义：cis6280-world-models/notes/lessons/11-four-uses.md；运行：uv run python ch11_four_uses.py
玩具（编的）：一维小车，动作是加速度（−1 到 1），10 步内停到目标；采样 100 条、看 10 步、迭代 5 轮和讲义一致。
"""

import numpy as np

HORIZON, GOAL = 10, 3.0


class WorldModel:
    """小车的动力学，顺便数自己被调用了多少次。"""

    def __init__(self):
        self.calls = 0

    def step(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """state = [..., (位置, 速度)]；一批候选算作各调用一次。"""
        self.calls += action.size
        vel = state[..., 1] + 0.3 * action
        return np.stack([state[..., 0] + vel, vel], axis=-1)


def rollout_cost(model: WorldModel, state: np.ndarray, plans: np.ndarray) -> np.ndarray:
    """把每条动作序列在模型里走完，打分：离目标多远 + 还剩多少速度。"""
    s = np.repeat(state[None], len(plans), axis=0)
    for t in range(plans.shape[1]):
        s = model.step(s, plans[:, t])
    return np.abs(s[:, 0] - GOAL) + np.abs(s[:, 1])


def cem_plan(
    model: WorldModel, state: np.ndarray, rng, samples: int = 100, iters: int = 5, elite: int = 10
) -> np.ndarray:
    """B 在线规划：采样 → 打分 → 留下最好的几条 → 围着它们再采样。"""
    mean, std = np.zeros(HORIZON), np.ones(HORIZON)
    for _ in range(iters):
        plans = np.clip(rng.normal(mean, std, size=(samples, HORIZON)), -1, 1)
        best = plans[np.argsort(rollout_cost(model, state, plans))[:elite]]
        mean, std = best.mean(axis=0), best.std(axis=0) + 1e-3
    return mean


def policy(state: np.ndarray, gains: tuple[float, float]) -> float:
    """A 部署时只有这一行：看状态，出动作，不碰世界模型。"""
    return float(np.clip(gains[0] * (GOAL - state[0]) - gains[1] * state[1], -1, 1))


def train_in_imagination(model: WorldModel, rng, trials: int = 300) -> tuple[float, float]:
    """A 离线想象：训练时在模型里试很多组参数，挑最好的一组。"""
    best, best_cost = (0.0, 0.0), np.inf
    for gains in rng.uniform(0, 5, size=(trials, 2)):
        s = np.zeros(2)
        for _ in range(HORIZON):
            s = model.step(s, np.array(policy(s, tuple(gains))))
        c = abs(s[0] - GOAL) + abs(s[1])
        if c < best_cost:
            best, best_cost = tuple(gains), c
    return best


def main() -> None:
    rng = np.random.default_rng(0)
    print("\n第二步 B 在线规划：出一个动作要调用多少次世界模型")
    m = WorldModel()
    plan = cem_plan(m, np.zeros(2), rng)
    calls = m.calls
    print(
        "调用",
        calls,
        "次；照这个计划走，最后离目标加剩余速度",
        round(float(rollout_cost(m, np.zeros(2), plan[None])[0]), 3),
    )
    print("\n第二步 A 离线想象：训练时调用很多次，部署时一次都不用")
    m = WorldModel()
    gains = train_in_imagination(m, rng)
    print("训练调用", m.calls, "次；部署时出一个动作：", round(policy(np.zeros(2), gains), 2), "，调用 0 次")
    print("\n第四步 频率换算")
    for name, hz in [("VLA 50 Hz", 50), ("DreamZero 7 Hz", 7), ("AHA-WAM 24.17 Hz", 24.17)]:
        print(name, "→", round(1000 / hz, 1), "ms 一次")
    print("V-JEPA 2-AC 16 s 一次 →", round(1 / 16, 2), "Hz")


if __name__ == "__main__":
    main()
