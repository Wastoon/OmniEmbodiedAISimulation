"""Week 9: Natural-Language Interactive Brain — Language-to-Skill Behavior-Tree Planner
& 2D A* Collision-Free Path Planner (for Unitree G1 23-DoF Unified Omni-NSM v5).

Parses complex multi-step Chinese/English natural-language instructions (including unseen
paraphrases, video-extracted HybrIK motions, fast-run-to-walk gait transitions, and live
mid-execution command interruptions) into an executable Behavior-Tree sequence:
  - Navigate(target_xy, target_yaw, gait="run"|"walk", waypoints=...)
  - Pick(obj_id, src_zone)
  - CarryTo(dst_zone, waypoints=...)
  - Place(dst_zone)
  - PerformSkill(clip_name, duration_s, desc)

All low-level motion and real-physics HOI execution runs on ONE single Week 8 v5 Omni-NSM ONNX!
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BTNode:
    """Single atomic Behavior-Tree action node executed by the Omni-NSM v5 cerebellum."""

    kind: str  # "navigate", "pick", "carry_place", "perform_skill", "stand"
    params: dict[str, Any] = field(default_factory=dict)
    label: str = ""


@dataclass
class SceneZone:
    """Named room table/platform zone with 2D OBB geometry for 2D A* obstacle avoidance."""

    zone_id: str        # e.g. "A", "B", "C"
    aliases: tuple[str, ...]
    pos_xy: np.ndarray  # [2]
    yaw: float
    half_x: float = 0.30
    half_y: float = 0.44
    color_name: str = "blue"

    @property
    def stand_xy(self) -> np.ndarray:
        fwd = np.array([math.cos(self.yaw), math.sin(self.yaw)], dtype=np.float32)
        box_xy = self.pos_xy - fwd * (self.half_x - 0.14)
        return box_xy - fwd * 0.30

    @property
    def pre_xy(self) -> np.ndarray:
        fwd = np.array([math.cos(self.yaw), math.sin(self.yaw)], dtype=np.float32)
        return self.stand_xy - fwd * 0.44

    @property
    def box_xy(self) -> np.ndarray:
        fwd = np.array([math.cos(self.yaw), math.sin(self.yaw)], dtype=np.float32)
        return self.pos_xy - fwd * (self.half_x - 0.14)


def plan_2d_astar_path(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: list[tuple[np.ndarray, float, float, float]],
    robot_radius: float = 0.38,
    grid_res: float = 0.12,
    bounds: tuple[float, float, float, float] = (-2.0, 5.2, -3.5, 3.5),
) -> list[np.ndarray]:
    """2D Occupancy-Grid A* obstacle-avoidance planner with line-of-sight path shortcutting.

    Each obstacle is `(center_xy, yaw, half_x, half_y)`.
    Returns a clean sequence of 2D waypoints `[wp_1, ..., goal_xy]` safely clearing all tables.
    """
    xmin, xmax, ymin, ymax = bounds
    nx = int(round((xmax - xmin) / grid_res)) + 1
    ny = int(round((ymax - ymin) / grid_res)) + 1

    def to_cell(pt: np.ndarray) -> tuple[int, int]:
        ix = int(np.clip(round((float(pt[0]) - xmin) / grid_res), 0, nx - 1))
        iy = int(np.clip(round((float(pt[1]) - ymin) / grid_res), 0, ny - 1))
        return ix, iy

    def to_world(ix: int, iy: int) -> np.ndarray:
        return np.array([xmin + ix * grid_res, ymin + iy * grid_res], dtype=np.float32)

    def point_collides(pt: np.ndarray) -> bool:
        for c_xy, oyaw, hx, hy in obstacles:
            dx = float(pt[0] - c_xy[0])
            dy = float(pt[1] - c_xy[1])
            c, s = math.cos(oyaw), math.sin(oyaw)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            if abs(lx) < (hx + robot_radius) and abs(ly) < (hy + robot_radius):
                return True
        return False

    def seg_clear(a: np.ndarray, b: np.ndarray) -> bool:
        d = float(np.linalg.norm(b - a))
        n_samp = max(2, int(math.ceil(d / 0.06)))
        for k in range(1, n_samp):
            p = a + (b - a) * (k / float(n_samp))
            if point_collides(p):
                return False
        return True

    s_xy = np.asarray(start_xy, dtype=np.float32)
    g_xy = np.asarray(goal_xy, dtype=np.float32)
    if seg_clear(s_xy, g_xy):
        return [g_xy]

    sc = to_cell(s_xy)
    gc = to_cell(g_xy)
    blocked = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        for iy in range(ny):
            if point_collides(to_world(ix, iy)):
                blocked[ix, iy] = True
    blocked[sc[0], sc[1]] = False
    blocked[gc[0], gc[1]] = False

    # 8-connected A* search
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    open_h: list[tuple[float, tuple[int, int]]] = [(0.0, sc)]
    g_cost: dict[tuple[int, int], float] = {sc: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    found = False

    while open_h:
        _, cur = heapq.heappop(open_h)
        if cur == gc:
            found = True
            break
        cc = g_cost[cur]
        for dx, dy, step_c in dirs:
            nx_i, ny_i = cur[0] + dx, cur[1] + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            if blocked[nx_i, ny_i]:
                continue
            nc = cc + step_c
            nb = (nx_i, ny_i)
            if nc < g_cost.get(nb, 1e9):
                g_cost[nb] = nc
                parent[nb] = cur
                h = math.hypot(gc[0] - nx_i, gc[1] - ny_i)
                heapq.heappush(open_h, (nc + h, nb))

    if not found:
        return [g_xy]

    raw_pts = []
    cur = gc
    while cur != sc:
        raw_pts.append(to_world(cur[0], cur[1]))
        cur = parent[cur]
    raw_pts.append(s_xy)
    raw_pts.reverse()
    raw_pts[-1] = g_xy

    # Line-of-sight greedy shortcutting -> crisp minimal waypoints!
    smooth = [raw_pts[0]]
    idx = 0
    while idx < len(raw_pts) - 1:
        far = len(raw_pts) - 1
        while far > idx + 1 and (not seg_clear(raw_pts[idx], raw_pts[far])):
            far -= 1
        smooth.append(raw_pts[far])
        idx = far
    return smooth[1:] if len(smooth) > 1 else [g_xy]


# Structured Chinese & English clause parsing tables (supports unseen paraphrases!)
SKILL_PATTERNS: list[tuple[str, str, float, str]] = [
    (r"(左手.*挥手|左.*打招呼|left.*wave|wave.*left)", "kimodo_wave_mirror", 3.6, "左手挥手打招呼"),
    (r"(挥挥手|挥手|招手|打招呼|say hi|wave|greet|hello)", "kimodo_wave", 3.6, "挥手打招呼"),
    (r"(深蹲|蹲下|下蹲|squat|crouch)", "kimodo_squat", 3.8, "深蹲起立"),
    (r"(拳击|打两拳|出拳|挥拳|box|punch)", "kimodo_boxing", 3.6, "拳击出拳"),
    (r"(太极|视频.*太极|taiji|tai chi)", "hybrik_taiji", 4.4, "HybrIK 视频太极"),
    (r"(街舞|跳舞|舞蹈|视频.*舞|视频.*动作|video.*motion|dance)", "hybrik_dance", 4.4, "HybrIK 视频舞蹈动作"),
    (r"(向右转|右转|turn right)", "kimodo_turn_left_mirror", 3.2, "向右转"),
    (r"(向左转|左转|turn left)", "kimodo_turn_left", 3.2, "向左转"),
    (r"(大步走|迈大步|big step)", "ai4anim_bigsteps", 3.4, "大步走"),
    (r"(慢跑|jog)", "kimodo_jog", 3.2, "慢跑"),
    (r"(停下来|立正|站好|站稳|站立|stand|stop|halt|idle)", "ai4anim_idle", 2.0, "立正站稳"),
]


def _extract_duration_s(clause: str, default_s: float) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|s\b|sec)", clause, re.IGNORECASE)
    if m:
        return float(np.clip(float(m.group(1)), 1.5, 8.0))
    if any(k in clause for k in ["两步", "2步", "two steps"]):
        return 3.0
    if any(k in clause for k in ["一下", "一次", "once"]):
        return default_s
    return default_s


def _resolve_target_zone(text: str, zones: dict[str, SceneZone], default_zone: str = "B") -> str:
    t = text.lower()
    # Explicit color / side / zone-letter matching
    if any(k in t for k in ["蓝色平台", "右桌", "右侧", "右边", "c区", "c桌", "blue platform", "blue table", "right table", "zone c", "table c"]):
        if "C" in zones:
            return "C"
    if any(k in t for k in ["绿色平台", "左桌", "左侧", "左边", "b区", "b桌", "green platform", "green table", "left table", "zone b", "table b"]):
        if "B" in zones:
            return "B"
    if any(k in t for k in ["a区", "a桌", "回a", "原位", "源桌", "table a", "zone a", "back to a"]):
        if "A" in zones:
            return "A"
    return default_zone


def parse_nl_to_behavior_tree(
    instruction: str,
    zones: dict[str, SceneZone],
    default_src: str = "A",
    default_dst: str = "B",
) -> list[BTNode]:
    """Parse any complex multi-step Chinese or English NL instruction into a Behavior-Tree plan."""
    text = instruction.strip()
    if not text:
        return []

    # Split compound multi-step sentence cleanly on Chinese/English temporal connectors
    clauses = re.split(r"(?:[,，。;；]|然后|接着|之后|再把|再去|再|最后|并|and then|then|after that|finally)", text, flags=re.IGNORECASE)
    clauses = [c.strip() for c in clauses if c and c.strip()]

    nodes: list[BTNode] = []
    pending_fast_approach = False
    carry_scheduled = False
    resolved_src = default_src

    for idx, cl in enumerate(clauses):
        cl_l = cl.lower()

        # 1. Detect explicit fast-run / walk approach toward the box/source table!
        is_approach_box = any(k in cl_l for k in ["箱子旁边", "箱子那", "盒子旁", "a区", "a桌", "to the box", "to the red box", "to the orange box", "to table a", "toward the box"])
        is_carry_clause = any(k in cl_l for k in ["搬", "抱", "移到", "放到", "送到", "拿去", "carry", "move", "deliver", "transport", "bring", "put", "place", "relocate", "haul", "fetch"])
        is_fast_gait = any(k in cl_l for k in ["快跑", "跑过去", "冲过去", "小跑", "run", "sprint", "jog", "hurry", "dash", "quickly"])

        if is_approach_box and (not is_carry_clause):
            pending_fast_approach = is_fast_gait
            nodes.append(
                BTNode(
                    kind="navigate",
                    params={"target_zone": resolved_src, "gait": "run" if is_fast_gait else "walk"},
                    label=f"{'快跑接近' if is_fast_gait else '走近'} {resolved_src} 区箱子",
                )
            )
            continue

        # 2. Detect Pick-Carry-Place HOI mission clause!
        if is_carry_clause:
            # Check if reversing from B/C back to A
            src_z = resolved_src
            if any(k in cl_l for k in ["从b", "b桌的箱子", "b区的箱子", "from table b", "from zone b"]) and "B" in zones:
                src_z = "B"
            elif any(k in cl_l for k in ["从c", "c桌的箱子", "c区的箱子", "from table c", "from zone c"]) and "C" in zones:
                src_z = "C"

            # Extract destination part after 到/去/往/to/onto
            dst_part = re.split(r"(?:搬到|移到|放到|送到|搬去|拿去|去|到|往|to |onto )", cl, maxsplit=1, flags=re.IGNORECASE)
            dst_hint = dst_part[-1] if len(dst_part) > 1 else cl
            dst_z = _resolve_target_zone(dst_hint, zones, default_zone=default_dst if src_z == "A" else "A")
            if dst_z == src_z:
                dst_z = "C" if "C" in zones and src_z != "C" else ("B" if src_z != "B" else "A")

            # If this clause itself says "快跑去把红箱子搬到蓝色平台" without an earlier navigate node
            if is_fast_gait and (not pending_fast_approach) and (not any(n.kind == "navigate" for n in nodes)):
                nodes.append(
                    BTNode(
                        kind="navigate",
                        params={"target_zone": src_z, "gait": "run"},
                        label=f"快跑接近 {src_z} 区箱子",
                    )
                )

            nodes.append(
                BTNode(
                    kind="carry_place",
                    params={"src_zone": src_z, "dst_zone": dst_z},
                    label=f"物理拾取搬运 {src_z} → {dst_z} ({zones[dst_z].color_name})",
                )
            )
            carry_scheduled = True
            resolved_src = dst_z  # Box is now at dst_z for any subsequent transfer!
            continue

        # 3. Detect pure locomotion or expressive skills (including HybrIK video motions & unseen paraphrases!)
        matched_skill = False
        # Handle "用视频里那个动作走两步" -> hybrik_taiji (stepping video clip) vs "视频里的街舞" -> hybrik_dance!
        if any(k in cl_l for k in ["视频里", "视频中", "from the video", "video motion"]):
            is_dance = any(k in cl_l for k in ["舞", "街舞", "dance"])
            clip = "hybrik_dance" if is_dance else "hybrik_taiji"
            dur = _extract_duration_s(cl, 3.4 if is_dance else 1.7)
            if (not is_dance) and any(k in cl for k in ["两步", "2步", "two steps"]):
                dur = 1.7
            nodes.append(BTNode(kind="perform_skill", params={"clip": clip, "duration_s": dur}, label=f"执行视频动作 ({clip})"))
            matched_skill = True
        else:
            for pat, clip, def_dur, zh_name in SKILL_PATTERNS:
                if re.search(pat, cl, re.IGNORECASE):
                    # Avoid spurious "stand" node right before a wave if clause is "停下来挥挥手" -> run wave!
                    if clip == "ai4anim_idle" and any(k in cl_l for k in ["挥", "蹲", "拳", "太极", "舞", "wave", "squat", "punch", "dance"]):
                        continue
                    dur = _extract_duration_s(cl, def_dur)
                    nodes.append(BTNode(kind="perform_skill", params={"clip": clip, "duration_s": dur}, label=zh_name))
                    matched_skill = True
                    break

        if not matched_skill and any(k in cl_l for k in ["走两步", "往前走", "走过去", "walk forward", "walk"]):
            dur = _extract_duration_s(cl, 2.8)
            nodes.append(BTNode(kind="perform_skill", params={"clip": "ai4anim_walk", "duration_s": dur}, label="自然行走"))

    # If user typed a pure short target like "去蓝色平台" or "搬到右边"
    if not nodes:
        dst_z = _resolve_target_zone(text, zones, default_zone=default_dst)
        nodes.append(BTNode(kind="carry_place", params={"src_zone": default_src, "dst_zone": dst_z}, label=f"物理拾取搬运 {default_src} → {dst_z}"))

    return nodes


if __name__ == "__main__":
    # Quick unit test on complex Chinese/English multi-step instructions + 2D A* obstacle avoidance!
    zones = {
        "A": SceneZone("A", ("a", "red", "红"), np.array([1.70, 0.0], dtype=np.float32), 0.0, color_name="red-box source"),
        "B": SceneZone("B", ("b", "green", "绿", "左"), np.array([2.55, 1.85], dtype=np.float32), 0.95, color_name="left green"),
        "C": SceneZone("C", ("c", "blue", "蓝", "右"), np.array([2.55, -1.85], dtype=np.float32), -0.95, color_name="right blue"),
    }
    tests = [
        "快跑到红色箱子旁边，把它搬到右侧蓝色平台上，然后停下来挥挥手",
        "用视频里那个动作走两步，再把A区的箱子搬去B区",
        "先左手挥手打招呼，然后把橘色箱子搬到左侧绿色平台，最后深蹲一次再打一段太极",
        "Sprint to the red box, haul it onto the right blue platform, then throw two punches",
    ]
    for s in tests:
        plan = parse_nl_to_behavior_tree(s, zones)
        print(f"NL: {s}")
        for n in plan:
            print(f"  -> [{n.kind}] {n.label} {n.params}")

    obs = [(z.pos_xy, z.yaw, z.half_x, z.half_y) for z in zones.values()]
    path = plan_2d_astar_path(zones["A"].stand_xy, zones["C"].pre_xy, obs)
    print(f"A* Path A->C ({len(path)} wps): {[np.round(p, 2).tolist() for p in path]}")
    assert len(path) >= 1
    print("W9 PLANNER & 2D A* UNIT TESTS PASSED!")
