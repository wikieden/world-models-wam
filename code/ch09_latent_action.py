"""第 9 章 · 隐动作：不给动作标签，只看前后两帧，8 个码能不能自己对上 8 个方向。

讲义：cis6280-world-models/notes/lessons/09-latent-action.md；运行：uv run python ch09_latent_action.py
玩具（编的）：画面是 5 个数，前 2 个是杯子位置，后 3 个是背景（颜色、光线）；每步往 8 个方向之一推 1 格。
这里的 encoder 直接用"后一帧减前一帧"，再做 k-means 当 VQ；真实的 LAM 用网络学这一步。
"""

import numpy as np

ANGLES = np.arange(8) * np.pi / 4
MOVES = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)


def make_pairs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n 对前后帧，以及（训练时不许看的）真实方向编号。"""
    k = rng.integers(0, 8, n)
    now = rng.normal(0, 3, size=(n, 5))
    move = np.concatenate([MOVES[k], np.zeros((n, 3))], axis=1)
    return now, now + move + rng.normal(0, 0.05, (n, 5)), k


def learn_codebook(delta: np.ndarray, size: int = 8, iters: int = 20) -> np.ndarray:
    """VQ 码本：先挑互相离得最远的点当起点，再做 k-means。"""
    codes = [delta[0]]
    while len(codes) < size:
        d = np.min([((delta - c) ** 2).sum(1) for c in codes], axis=0)
        codes.append(delta[d.argmax()])
    book = np.array(codes)
    for _ in range(iters):
        idx = encode(delta, book)
        book = np.array([delta[idx == j].mean(0) if (idx == j).any() else book[j] for j in range(size)])
    return book


def encode(delta: np.ndarray, book: np.ndarray) -> np.ndarray:
    """甲：把"变了什么"压成一个码。"""
    return ((delta[:, None] - book[None]) ** 2).sum(-1).argmin(1)


def decode(now: np.ndarray, code: np.ndarray, book: np.ndarray) -> np.ndarray:
    """乙：只拿前一帧和码，重建后一帧；这就是一个动作是隐动作的世界模型。"""
    return now + book[code]


def purity(code: np.ndarray, truth: np.ndarray, size: int = 8) -> float:
    """每个码里占多数的真实方向占比：1.0 表示一个码对应一个方向。"""
    return sum(np.bincount(truth[code == j]).max() for j in range(size) if (code == j).any()) / len(code)


def main() -> None:
    rng = np.random.default_rng(0)
    now, nxt, truth = make_pairs(2000, rng)
    print("\n第二步 瓶颈有多窄：8 个码 =", int(np.log2(8)), "bit，而一帧画面是", now.shape[1], "个实数")
    book = learn_codebook(nxt - now)
    code = encode(nxt - now, book)
    print("\n第二步 没看过标签，码和真实方向对得上吗")
    print("一致程度", round(purity(code, truth), 3))
    print("\n第三步 decoder 就是世界模型：重建后一帧的误差")
    print(
        "用码",
        round(float(np.abs(decode(now, code, book) - nxt).mean()), 3),
        " 直接抄前一帧",
        round(float(np.abs(now - nxt).mean()), 3),
    )
    print("\n第四步 只用 40 条带标签的机器人数据，把码翻译成真实动作")
    few = rng.choice(len(code), 40, replace=False)
    command = 2.0 * MOVES[truth]  # 机器人的指令单位不同：2 才走 1 格
    table = np.array([command[few][code[few] == j].mean(0) if (code[few] == j).any() else [0, 0] for j in range(8)])
    print("翻译后的动作误差", round(float(np.abs(table[code] - command).mean()), 3))


if __name__ == "__main__":
    main()
