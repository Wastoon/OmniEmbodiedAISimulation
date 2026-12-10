#!/usr/bin/env python3
"""
Real-Time Bilingual (Chinese + English) Natural-Language Motion Controller for Unitree G1 23-DoF.

Translates arbitrary single or multi-step natural-language commands into a velocity-safe,
smoothly-blended skill execution queue for our Clip-ID-Free Universal G1 23-DoF Tracker:
  - Example 1: "往前走3秒，然后右转，停下来深蹲一次，再左手挥手打招呼，最后打一段太极"
  - Example 2: "Walk forward slowly, carry a box, then throw two punches and dance"
  - Supports BOTH zero-latency offline bilingual parsing AND optional LLM JSON planning
    (when GEMINI_API_KEY / OPENAI_API_KEY is present and --llm is passed).
  - Automatically leverages L/R mirrored skills in the universal library (e.g. "右转" ->
    `kimodo_turn_left_mirror`, "左手挥手" -> `kimodo_wave_mirror`)!
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class SkillStep:
    clip_name: str
    duration_s: float
    label_zh: str
    reason: str = ""


# Canonical skill catalog mapping semantic intents -> universal motion library clip names
SKILL_CATALOG: list[dict[str, Any]] = [
    {
        "clip": "ai4anim_idle",
        "label_zh": "立正站立",
        "default_s": 2.5,
        "speed": 0.0,
        "keywords": [
            "停下", "停止", "站立", "站好", "立正", "原地", "待命", "休息", "别动",
            "stop", "stand", "idle", "halt", "pause", "still", "wait",
        ],
    },
    {
        "clip": "kimodo_turn_left_mirror",
        "label_zh": "行走右转",
        "default_s": 5.3,
        "speed": 0.75,
        "keywords": [
            "右转", "向右转", "往右转", "向右拐", "往右拐", "右拐",
            "turn right", "go right", "curve right", "right turn",
        ],
    },
    {
        "clip": "kimodo_turn_left",
        "label_zh": "行走左转",
        "default_s": 5.3,
        "speed": 0.75,
        "keywords": [
            "左转", "向左转", "往左转", "向左拐", "往左拐", "左拐", "转弯",
            "turn left", "go left", "curve left", "left turn", "turn",
        ],
    },
    {
        "clip": "kimodo_carry_box",
        "label_zh": "双手抱箱走",
        "default_s": 4.0,
        "speed": 0.75,
        "keywords": [
            "抱箱", "搬箱", "抱东西", "搬东西", "搬运", "端着", "捧着", "抱起",
            "carry", "box", "hold box", "transport", "deliver",
        ],
    },
    {
        "clip": "kimodo_squat",
        "label_zh": "深蹲起立",
        "default_s": 5.3,
        "speed": 0.0,
        "keywords": [
            "深蹲", "蹲下", "下蹲", "蹲起", "蹲一", "俯身",
            "squat", "crouch", "bend down", "kneel",
        ],
    },
    {
        "clip": "kimodo_wave_mirror",
        "label_zh": "左手挥手",
        "default_s": 4.8,
        "speed": 0.0,
        "keywords": [
            "左手挥", "左手招", "举左手", "用左手",
            "wave left", "left hand wave", "wave with left",
        ],
    },
    {
        "clip": "kimodo_wave",
        "label_zh": "挥手打招呼",
        "default_s": 4.8,
        "speed": 0.0,
        "keywords": [
            "挥手", "招手", "打招呼", "你好", "再见", "拜拜", "挥一挥", "举手",
            "wave", "hello", "hi", "greet", "goodbye", "bye",
        ],
    },
    {
        "clip": "kimodo_boxing",
        "label_zh": "拳击出拳",
        "default_s": 4.8,
        "speed": 0.0,
        "keywords": [
            "拳击", "打拳", "出拳", "格斗", "刺拳", "挥拳", "打两拳", "搏击",
            "box", "boxing", "punch", "jab", "fight", "spar",
        ],
    },
    {
        "clip": "hybrik_taiji",
        "label_zh": "太极拳(视频)",
        "default_s": 6.8,
        "speed": 0.0,
        "keywords": [
            "太极", "武术", "打套拳", "功夫", "练功", "气功",
            "taiji", "tai chi", "taichi", "martial", "kung fu", "wushu",
        ],
    },
    {
        "clip": "hybrik_dance",
        "label_zh": "舞蹈(视频)",
        "default_s": 6.8,
        "speed": 0.0,
        "keywords": [
            "跳舞", "街舞", "舞蹈", "蹦迪", "热舞", "跳个舞", "跳一段", "起舞",
            "dance", "dancing", "groove", "hiphop", "hip hop", "party",
        ],
    },
    {
        "clip": "kimodo_jog",
        "label_zh": "慢跑(Kimodo)",
        "default_s": 4.0,
        "speed": 1.15,
        "keywords": [
            "慢跑", "小跑", "匀速跑", "jog", "jogging", "trot",
        ],
    },
    {
        "clip": "ai4anim_run",
        "label_zh": "奔跑(AI4Anim)",
        "default_s": 4.0,
        "speed": 1.15,
        "keywords": [
            "跑步", "快跑", "奔跑", "跑起来", "冲刺", "跑几步", "跑一",
            "run", "running", "sprint", "dash", "fast",
        ],
    },
    {
        "clip": "ai4anim_bigsteps",
        "label_zh": "大步快走",
        "default_s": 3.5,
        "speed": 0.90,
        "keywords": [
            "大步", "大跨步", "快走", "迈大步", "急行",
            "big step", "bigstep", "stride", "brisk walk", "march",
        ],
    },
    {
        "clip": "kimodo_walk",
        "label_zh": "自然行走(Kimodo)",
        "default_s": 4.0,
        "speed": 0.88,
        "keywords": [
            "自然走", "轻快走", "kimodo走", "natural walk", "casual walk",
        ],
    },
    {
        "clip": "ai4anim_walk",
        "label_zh": "稳健前行",
        "default_s": 3.8,
        "speed": 0.76,
        "keywords": [
            "走路", "往前走", "向前走", "走两步", "走几步", "行走", "散步", "前进", "出发", "走一",
            "walk", "forward", "stroll", "go ahead", "move forward", "step forward",
        ],
    },
]

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _extract_duration_s(clause: str, default_s: float) -> float:
    # Match explicit seconds like "3秒", "4.5s", "3 seconds", "三秒"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|s\b|sec|second)", clause, flags=re.IGNORECASE)
    if m:
        return float(max(1.5, min(15.0, float(m.group(1)))))
    m_cn = re.search(r"([一二两三四五六七八九十])\s*秒", clause)
    if m_cn and m_cn.group(1) in _CN_NUM:
        return float(max(1.5, min(15.0, float(_CN_NUM[m_cn.group(1)]))))
    # Match repetition counts like "两次" / "2 times"
    m_rep = re.search(r"([一二两三四五]|\d+)\s*(?:次|遍|下|times)", clause, flags=re.IGNORECASE)
    if m_rep:
        tok = m_rep.group(1)
        cnt = _CN_NUM.get(tok, int(tok) if tok.isdigit() else 1)
        return float(max(default_s, min(16.0, default_s * cnt)))
    return float(default_s)


def _split_clauses(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(
        r"[，,。；;！!、\n]+|\s*(?:然后|接着|之后|随后|最后|并且|再去|再|(?<=秒)后|(?<=次)后|and then|then|after that|next|finally|\band\b)\s*",
        text,
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p and p.strip()]


def _clip_speed(clip_name: str) -> float:
    for item in SKILL_CATALOG:
        if item["clip"] == clip_name:
            return float(item["speed"])
    return 0.0


def insert_velocity_bridges(
    steps: list[SkillStep],
    available_clips: set[str],
    current_speed: float = 0.0,
) -> list[SkillStep]:
    """Ensure smooth velocity transitions: insert brief walk buffers when |Δv| >= 0.95 m/s."""
    out: list[SkillStep] = []
    prev_v = current_speed
    for st in steps:
        v = _clip_speed(st.clip_name)
        if abs(v - prev_v) >= 0.95 and "ai4anim_walk" in available_clips:
            out.append(SkillStep("ai4anim_walk", 1.2, "速度缓冲过渡", "velocity-safe bridge"))
        out.append(st)
        prev_v = v
    return out


def parse_natural_language_command(
    text: str,
    available_clips: list[str] | set[str],
    current_speed: float = 0.0,
    use_llm: bool = False,
) -> list[SkillStep]:
    """Parse Chinese/English natural-language instruction into an ordered list of SkillSteps."""
    avail = set(available_clips)

    if use_llm:
        llm_steps = _try_llm_plan(text, avail)
        if llm_steps:
            return insert_velocity_bridges(llm_steps, avail, current_speed=current_speed)

    clauses = _split_clauses(text)
    steps: list[SkillStep] = []

    for clause in clauses:
        cl_low = clause.lower()
        # Allow direct clip name invocation (including hot-loaded custom Kimodo/HybrIK clips!)
        direct_hit = None
        for cname in sorted(avail, key=len, reverse=True):
            if cname.lower() in cl_low:
                direct_hit = cname
                break
        if direct_hit is not None:
            steps.append(SkillStep(direct_hit, _extract_duration_s(clause, 4.0), direct_hit, f"direct:{clause}"))
            continue

        # Prefer specific non-idle actions over generic "停下来..." prefix in the same clause
        best_item = None
        best_score = 0
        for item in SKILL_CATALOG:
            if item["clip"] not in avail:
                continue
            for kw in item["keywords"]:
                if kw in cl_low:
                    is_cn = any("\u4e00" <= ch <= "\u9fff" for ch in kw)
                    base = len(kw) * (2 if is_cn else 1)
                    # De-prioritize generic idle when a concrete action (e.g. "停下来深蹲") is in the same clause
                    bonus = 0 if item["clip"] == "ai4anim_idle" else 3
                    score = base + bonus
                    if score > best_score:
                        best_score = score
                        best_item = item
        if best_item is not None:
            dur = _extract_duration_s(clause, best_item["default_s"])
            steps.append(SkillStep(best_item["clip"], dur, best_item["label_zh"], f"matched:{clause}"))

    return insert_velocity_bridges(steps, avail, current_speed=current_speed)


def _try_llm_plan(text: str, avail: set[str]) -> list[SkillStep] | None:
    """Optional OpenAI-compatible LLM planner when OPENAI_API_KEY is explicitly configured."""
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("NL_PLANNER_MODEL", "gpt-4o-mini")
    if not api_key:
        return None
    catalog_desc = "\n".join(
        f"- {it['clip']}: {it['label_zh']} (default {it['default_s']}s)"
        for it in SKILL_CATALOG
        if it["clip"] in avail
    )
    prompt = (
        "You are a humanoid robot motion planner for Unitree G1. "
        "Convert the user's Chinese or English command into a JSON list of objects "
        '[{"clip": "<clip_name>", "duration_s": <float>, "label_zh": "<short label>"}].\n'
        f"Available clips:\n{catalog_desc}\n"
        f"User command: {text}\nReturn ONLY valid JSON."
    )
    try:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = data["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        arr = json.loads(raw)
        steps = []
        for it in arr:
            c = str(it["clip"])
            if c in avail:
                steps.append(SkillStep(c, float(it.get("duration_s", 4.0)), str(it.get("label_zh", c)), "llm"))
        return steps or None
    except Exception:
        return None


if __name__ == "__main__":
    # Self-test on realistic Chinese & English natural-language commands
    demo_clips = {it["clip"] for it in SKILL_CATALOG}
    tests = [
        "先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，最后打一段太极",
        "慢跑4秒然后停下来打两拳，接着跳个舞",
        "Walk forward 3 seconds, carry a box, then turn left and wave hello",
        "抱箱子走5秒后立正站好",
    ]
    for q in tests:
        plan = parse_natural_language_command(q, demo_clips)
        print(f"\n[Input] {q}")
        for idx, s in enumerate(plan, 1):
            print(f"  {idx}. {s.clip_name:24s} ({s.duration_s:4.1f}s) | {s.label_zh} [{s.reason}]")
