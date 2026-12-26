"""第 7 章 · 长上下文：窗口够不够长，多记几秒要付多少。

讲义：cis6280-world-models/notes/lessons/07-long-context.md；运行：uv run python ch07_long_context.py
每秒 500 个 token 是编的；6 s 和 19.2 s 分别来自 DreamZero 和 Long-WAM。
"""

from collections import deque

TOK_PER_S = 500


def context_cost(seconds: float, base: float = 6.0) -> tuple[int, float, float]:
    """视频 token 数、相对 base 的倍数、全注意力计算量的倍数（平方）。"""
    r = seconds / base
    return round(seconds * TOK_PER_S), r, r * r


def recompute_tokens(context_s: float, chunk_s: float, cached: bool) -> int:
    """来一个新块时要重新算多少 token：有历史缓存就只算新块。"""
    return round((chunk_s if cached else context_s + chunk_s) * TOK_PER_S)


def cup_game(window_s: float, hide_at: float = 3.0, ask_at: float = 16.0, dt: float = 0.2) -> str:
    """猜杯子：第 3 秒球被扣进左杯，第 16 秒问球在哪；记忆就是最近 window_s 秒的画面。"""
    memory = deque(maxlen=round(window_s / dt))
    for i in range(round(ask_at / dt)):
        hiding = abs(i * dt - hide_at) < dt / 2
        memory.append("球进左杯" if hiding else "三个杯子扣着")
    return "左杯" if "球进左杯" in memory else "不知道"


def main() -> None:
    print("\n第一步 猜杯子：窗口够不够长")
    for w in (6.0, 19.2):
        print(f"窗口 {w} s → {cup_game(w)}")
    print("\n第二步 多记几秒的代价")
    for s in (6.0, 19.2):
        n, r, r2 = context_cost(s)
        print(f"{s} s → {n} token，{r:.1f} 倍；全注意力 {r2:.1f} 倍")
    print("\n第四步 历史能缓存时，来一个 1.6 s 的新块要重算多少 token（上下文 19.2 s）")
    print("不缓存", recompute_tokens(19.2, 1.6, cached=False), " 缓存", recompute_tokens(19.2, 1.6, cached=True))


if __name__ == "__main__":
    main()
