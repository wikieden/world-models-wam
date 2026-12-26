"""第 8 章 · 耦合强度轴：三个问题就能把一个方法放到轴上。

讲义：cis6280-world-models/notes/lessons/08-coupling-axis.md；运行：uv run python ch08_coupling_axis.py
视频前向次数里，P1、P3 的数是编的量级；P2 只跑一次、P4 和纯 VLA 不跑，来自讲义第二步。
"""

from dataclasses import dataclass


@dataclass
class Method:
    """一个方法的四个事实。"""

    name: str
    learns_future: bool  # 训练时有没有学预测未来
    runs_video: bool  # 推理时视频网络跑不跑
    full_future: bool  # 推理时会不会把未来完整生成出来
    one_network: bool  # 未来和动作是不是同一个网络一起出


EXAMPLES = [
    Method("UniPi", True, True, True, False),
    Method("VPP", True, True, False, False),
    Method("DreamZero", True, True, True, True),
    Method("FLARE", True, False, False, False),
    Method("π0", False, False, False, False),
]


def place(m: Method) -> str:
    """依次问：学过未来吗 → 推理时跑视频吗 → 完整生成吗 → 同一个网络吗。"""
    if not m.learns_future:
        return "纯 VLA"
    if not m.runs_video:
        return "P4 辅助 loss"
    if not m.full_future:
        return "P2 借视频特征"
    return "P3 联合生成" if m.one_network else "P1 先想后做"


def survey_class(runs_video: bool, renders_pixels: bool) -> str:
    """新综述的三分法：只看推理时必须生成什么。"""
    if not runs_video:
        return "video-generation-free"
    return "rendered futures" if renders_pixels else "latent futures"


def video_tokens_per_decision(forwards: int, tokens: int = 3000) -> int:
    """一次决策里视频 token 被算了多少遍（粗看推理成本）。"""
    return forwards * tokens


def main() -> None:
    print("\n第二步 五个代表各在哪个位置")
    for m in EXAMPLES:
        print(f"{m.name:<10} → {place(m)}")
    print("\n第三步 一次决策要算多少视频 token（P1 按 50 步、P3 按 4 步估）")
    for name, n in [("P1", 50), ("P2", 1), ("P3", 4), ("P4", 0), ("纯 VLA", 0)]:
        print(f"{name:<6} {video_tokens_per_decision(n):>7}")
    print("\n第四步 综述的三分法")
    print("P1（解码成画面）→", survey_class(True, True))
    print("P3（不解码）    →", survey_class(True, False))
    print("P4             →", survey_class(False, False))


if __name__ == "__main__":
    main()
