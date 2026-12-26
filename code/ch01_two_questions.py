"""第 1 章 · 两个问题：policy、世界模型和联合分布，在一张小表里各占哪一格。

讲义：cis6280-world-models/notes/lessons/01-two-questions.md；运行：uv run python ch01_two_questions.py
玩具设定（编的）：方块在中间，动作是"往左推 / 往右推"，结果是"到左边 / 没动 / 到右边"。
"""

import numpy as np

ACTIONS = ["往左推", "往右推"]
OUTCOMES = ["到左边", "没动", "到右边"]
POLICY = np.array([0.2, 0.8])  # p(A|h)：指令是"把方块放到右边"
WORLD = np.array([[0.9, 0.1, 0.0], [0.0, 0.2, 0.8]])  # p(Y|h,A)：每一行是一个动作的后果


def joint(policy: np.ndarray, world: np.ndarray) -> np.ndarray:
    """链式法则：p(Y,A|h) = p(A|h)·p(Y|h,A)。行是动作，列是结果。"""
    return policy[:, None] * world


def world_model_error(pred: np.ndarray, true: np.ndarray) -> float:
    """世界模型的考卷：预测的后果分布和真实的差多少（平均总变差）。"""
    return float(0.5 * np.abs(pred - true).sum(axis=1).mean())


def task_success(policy: np.ndarray, true_world: np.ndarray, goal: int) -> float:
    """policy 的考卷：照它做动作，任务成功的概率。"""
    return float(joint(policy, true_world)[:, goal].sum())


def main() -> None:
    print("\n第 1 步 世界模型：动作是你给的")
    print("给定'往右推' →", dict(zip(OUTCOMES, WORLD[1].tolist())))
    print("\n第 1 步 policy：动作是它给的")
    print(dict(zip(ACTIONS, POLICY.tolist())))
    print("\n第 2 步 两半相乘就是联合分布（行 = 动作，列 = 结果）")
    j = joint(POLICY, WORLD)
    print(j, " 总和", round(float(j.sum()), 6))
    print("把动作加总掉，方块最后在哪：", dict(zip(OUTCOMES, j.sum(axis=0).round(2).tolist())))
    print("\n第 3 步 两张不同的考卷")
    blurry = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])  # 一个不太准的世界模型
    print("世界模型看预测误差：", round(world_model_error(blurry, WORLD), 2))
    print("policy 看任务成功率：", round(task_success(POLICY, WORLD, goal=2), 2))


if __name__ == "__main__":
    main()
