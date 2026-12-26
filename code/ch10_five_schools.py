"""第 10 章 · 五派：同一个问题"往右推会怎样"，五种形状的答案。

讲义：cis6280-world-models/notes/lessons/10-five-schools.md；运行：uv run python ch10_five_schools.py
玩具（编的）：一维 32 像素的画面，杯子占 3 个像素；每推一下，速度 +1，每步位置加速度。
这里直接用真实规则代替学出来的模型，只比较"答案长什么样"。
"""

import numpy as np

WIDTH, GOAL = 32, 20


def physics(state: np.ndarray, push: float) -> np.ndarray:
    """W5 物理量：状态 = [位置, 速度]，规则写死。"""
    pos, vel = state
    vel = vel + push
    return np.array([pos + vel, vel])


def render(state: np.ndarray) -> np.ndarray:
    """W4 像素：把状态画成 32 个像素。"""
    img = np.zeros(WIDTH)
    c = int(round(state[0]))
    img[max(0, c - 1) : c + 2] = 1.0
    return img


def encode_hidden(state: np.ndarray, scale: float = 0.1) -> np.ndarray:
    """W1 隐状态：几个只有模型自己看得懂的数（这里是状态的一个旋转缩放）。"""
    r = np.array([[0.8, -0.6], [0.6, 0.8]])
    return scale * r @ state


def decode_hidden(h: np.ndarray, scale: float = 0.1) -> np.ndarray:
    """W1 能还原：隐状态 → 状态 → 画面。"""
    r = np.array([[0.8, -0.6], [0.6, 0.8]])
    return render(r.T @ h / scale)


def value(state: np.ndarray, goal: float = GOAL, gamma: float = 0.9) -> float:
    """W2 任务信号：只剩一个分数，离目标越近越高。"""
    return float(gamma ** abs(goal - state[0]))


def feature(img: np.ndarray) -> np.ndarray:
    """W3 特征：只留重心和有没有东西，背景细节丢掉，还原不回画面。"""
    mass = img.sum()
    return np.array([(img * np.arange(WIDTH)).sum() / max(mass, 1e-9) / WIDTH, float(mass > 0)])


def main() -> None:
    s0 = np.array([8.0, 0.0])
    s1 = physics(physics(s0, 3.0), 0.0)  # 推一下，再滑一步
    print("\n第一步 同一个问题：杯子在 8，往右推（速度 +3），两步后会怎样")
    h = encode_hidden(s1)
    print("\n第二步 W1 隐状态：", h.round(2), "→ 能画回去：", bool((decode_hidden(h) == render(s1)).all()))
    print("W2 任务信号：价值从", round(value(s0), 3), "升到", round(value(s1), 3))
    f, f_goal = feature(render(s1)), feature(render(np.array([GOAL, 0])))
    print("\n第三步 W3 特征：", f.round(3), " 离目标特征", round(float(np.abs(f - f_goal).sum()), 3))
    print("W4 像素：", "".join("█" if p else "·" for p in render(s1)))
    print("\n第四步 W5 物理量：位置", s1[0], " 速度", s1[1])
    print("\n第五步 预测出来的数有几个")
    print({"W1": 2, "W2": 1, "W3": len(feature(render(s1))), "W4": WIDTH, "W5": len(s1)})


if __name__ == "__main__":
    main()
