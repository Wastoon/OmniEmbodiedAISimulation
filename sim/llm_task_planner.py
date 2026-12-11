"""Real LLM High-Level Intent Understanding & Long-Horizon Task-Graph Planner
for Unitree G1 23-DoF + 50 Hz Unified Omni-NSM (K=12 Weight-Blended MoE).

Architecture (Hierarchical Brain-Cerebellum Decoupling):
  - High-Level Brain (This Module, ~0.3-1.5 Hz on-demand / on-interrupt):
      Real Pretrained LLM (`Qwen/Qwen2.5-1.5B-Instruct` locally on Apple Silicon MPS / CUDA,
      OR any OpenAI-compatible / Gemini / Doubao Ark / Ollama HTTP API) reads:
        1) Arbitrary Chinese/English natural-language user instruction;
        2) Live Semantic Scene Graph (objects, surfaces/tables, current carry state, robot pose).
      Outputs a Physics-Validated JSON **Task Graph** (`TaskGraph` of `SkillNode`s):
        - `skill_type`: `navigate` | `pick_carry_place` | `perform_skill` | `inspect` | `settle`
        - Discrete skill conditions: `target_object`, `goal_surface`, `gait`, `clip`,
          `duration_s`, `settle_after_s`, `waypoints`, `depends_on`
  - Stability-Aware Task-Graph Sanitizer (Critical Fix for Post-Action Tipping!):
      Automatically enforces smooth equilibrium bridges (`settle_after_s` via universal
      `ai4anim_idle` in Mode 5, NEVER out-of-distribution HOI Mode 0 in open space!) and
      validates all object/surface/clip references against the live Scene Graph & Omni-NSM library.
  - Low-Level Cerebellum (50 Hz `OmniNSMController` K=12 MoE):
      Fuses the active `SkillNode` high-level conditions + proprioception + 48-voxel local 3D
      occupancy to compute continuous K=12 expert blending weights omega_1..omega_12 in real time.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Canonical Omni-NSM v5 13-clip universal skill library
AVAILABLE_SKILLS: dict[str, str] = {
    "ai4anim_idle": "Stand calmly upright in universal equilibrium (safe idle / settle)",
    "ai4anim_walk": "Natural human walking forward",
    "ai4anim_bigsteps": "Long-stride human marching",
    "ai4anim_run": "Fast running / sprinting",
    "kimodo_walk": "Steady stylized human walk",
    "kimodo_jog": "Medium-speed jogging",
    "kimodo_turn_left": "Turn in place to the left",
    "kimodo_squat": "Deep fitness squat and stand back up",
    "kimodo_wave": "Friendly hand wave greeting",
    "kimodo_carry_box": "Walk while holding a box",
    "kimodo_boxing": "Two-hand boxing punch combo",
    "hybrik_taiji": "Tai Chi martial arts flow (retargeted from RGB video via HybrIK)",
    "hybrik_dance": "Dynamic street dance groove (retargeted from RGB video via HybrIK)",
}

VALID_SKILL_TYPES = ("navigate", "pick_carry_place", "perform_skill", "inspect", "settle")


@dataclass
class SkillNode:
    """Single discrete node in the LLM-generated Task Graph."""
    id: str
    skill_type: str  # navigate | pick_carry_place | perform_skill | inspect | settle
    label: str
    target_object: str | None = None
    src_surface: str | None = None
    goal_surface: str | None = None
    gait: str | None = None  # walk | run
    clip: str | None = None  # one of AVAILABLE_SKILLS
    duration_s: float = 3.0
    settle_after_s: float = 0.65
    waypoints: list[list[float]] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    # Optional open-vocabulary visual queries (for Week 10/11 Egocentric Fisheye + SigLIP!)
    target_query: str | None = None
    goal_query: str | None = None


@dataclass
class TaskGraph:
    """Structured long-horizon plan produced by the High-Level LLM Brain."""
    instruction: str
    intent_summary: str
    reasoning: str
    backend: str
    latency_ms: float
    nodes: list[SkillNode]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "intent_summary": self.intent_summary,
            "reasoning": self.reasoning,
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 1),
            "nodes": [asdict(n) for n in self.nodes],
        }


SYSTEM_PROMPT = """You are the High-Level Embodied AI Brain for a Unitree G1 23-DoF humanoid robot.
Given a user's natural-language command (Chinese or English) and the current Semantic Scene Graph (objects, surfaces/zones, carry state), you must decompose the user's intent into a safe, ordered JSON **Task Graph** executed by a 50 Hz Omni-NSM whole-body cerebellum.

Allowed `skill_type` values:
1. `"navigate"`: Walk or run to a named surface/zone (`goal_surface`, `gait`: `"walk"` or `"run"`). Only emit this BEFORE `"pick_carry_place"` if the user explicitly asks to run/sprint/approach first or walk to an empty zone.
2. `"pick_carry_place"`: Physically pick up `target_object` from `src_surface` (or its current location) and carry & place it onto `goal_surface`. Also include short English visual descriptions `target_query` and `goal_query` for the fisheye SigLIP vision module.
3. `"perform_skill"`: Execute an expressive or locomotion skill from the allowed `clip` list (`clip`, `duration_s` between 1.6 and 4.5).
4. `"inspect"`: Visually scan the room with the 160-deg fisheye head camera (`target_query`).
5. `"settle"`: Hold calm upright equilibrium (`duration_s`).

Allowed `clip` values (ONLY pick from these exact names):
- `kimodo_wave` (wave/greet/挥手/打招呼)
- `kimodo_squat` (squat/crouch/深蹲/下蹲)
- `kimodo_boxing` (boxing/punch/打拳/拳击)
- `hybrik_taiji` (tai chi/太极)
- `hybrik_dance` (dance/跳舞/街舞)
- `ai4anim_walk` (walk/走两步)
- `ai4anim_run` (run/sprint/快跑)
- `ai4anim_bigsteps` (big steps/大步走)
- `kimodo_jog` (jog/慢跑)
- `kimodo_turn_left` (turn around/转身)
- `ai4anim_idle` (stand still/停下/站立)

CRITICAL RULES:
- Output ONLY a single valid JSON object. No markdown fences, no extra prose outside JSON.
- Every node MUST reference valid `src_surface` / `goal_surface` IDs and `target_object` IDs from the provided Scene Graph (or `null` when not applicable).
- Respect the EXACT chronological order requested by the user AND include EVERY action mentioned (never drop the final action!).
  Example: User says "先挥挥手打招呼，然后把边桌上的木箱搬到橡木餐桌上放稳，最后打一段太极"
  -> You MUST emit 3 nodes:
     1) n1: perform_skill (clip="kimodo_wave", duration_s=2.4, settle_after_s=0.65)
     2) n2: pick_carry_place (target_object="wooden_crate", src_surface="prep_side_table", goal_surface="oak_dining_table", settle_after_s=0.80)
     3) n3: perform_skill (clip="hybrik_taiji", duration_s=2.6, settle_after_s=0.70)
- Always set `settle_after_s` to `0.65` (or `0.8` after boxing/squat/dance/pick_carry_place) so the 50 Hz cerebellum smoothly damps angular momentum into `ai4anim_idle` before the next skill!

Required JSON format:
{
  "intent_summary": "concise summary",
  "reasoning": "one sentence explaining task decomposition",
  "nodes": [
    {
      "id": "n1",
      "skill_type": "perform_skill",
      "label": "Wave greeting",
      "target_object": null,
      "src_surface": null,
      "goal_surface": null,
      "gait": null,
      "clip": "kimodo_wave",
      "duration_s": 2.4,
      "settle_after_s": 0.65,
      "target_query": null,
      "goal_query": null,
      "depends_on": []
    }
  ]
}"""


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the first valid JSON object from LLM output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Scan for balanced braces
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    cand = text[start : i + 1]
                    try:
                        obj = json.loads(cand)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


class LLMTaskGraphPlanner:
    """Unified High-Level LLM Planner supporting Local MPS/CUDA Qwen2.5 + Cloud APIs + Safe Validator."""

    def __init__(
        self,
        backend: str = "auto",  # auto | local_qwen | api | rule
        local_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        api_url: str | None = None,
        api_key: str | None = None,
        api_model: str | None = None,
    ) -> None:
        self.requested_backend = backend
        self.local_model_id = local_model_id
        self.api_url = api_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("LLM_API_URL")
        self.api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("ARK_API_KEY")
            or os.environ.get("LLM_API_KEY")
        )
        self.api_model = api_model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"

        self._tok = None
        self._model = None
        self._device = "cpu"
        self.active_backend = "rule_fallback"

        if backend in ("api", "auto") and self.api_key:
            self.active_backend = "api"
        elif backend in ("local_qwen", "auto"):
            if self._try_load_local_qwen():
                self.active_backend = f"local_{local_model_id.split('/')[-1]}({self._device})"
            elif backend == "local_qwen":
                print(f"  [LLM Planner] Warning: failed to load {local_model_id}; falling back to structured compiler.", flush=True)

    def _try_load_local_qwen(self) -> bool:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            cache_dir = Path.home() / ".cache/huggingface/hub"
            model_dir = cache_dir / f"models--{self.local_model_id.replace('/', '--')}"
            if not model_dir.exists():
                free_gb = shutil.disk_usage(Path.home()).free / (1024 ** 3)
                if free_gb < 2.2:
                    print(
                        f"  [LLM Brain] Disk guard: only {free_gb:.2f} GB free on local SSD (< 2.2 GB needed to cache {self.local_model_id}). "
                        "Set GEMINI_API_KEY / OPENAI_API_KEY / ARK_API_KEY for zero-disk Cloud LLM, or free 2.5 GB for local MPS Qwen.",
                        flush=True,
                    )
                    return False

            if torch.cuda.is_available():
                self._device = "cuda"
                dtype = torch.float16
            elif torch.backends.mps.is_available():
                self._device = "mps"
                dtype = torch.float16
            else:
                self._device = "cpu"
                dtype = torch.float32

            t0 = time.perf_counter()
            print(f"  [LLM Brain] Loading local pretrained LLM '{self.local_model_id}' on {self._device}...", flush=True)
            self._tok = AutoTokenizer.from_pretrained(self.local_model_id)
            self._model = AutoModelForCausalLM.from_pretrained(self.local_model_id, dtype=dtype).to(self._device)
            self._model.eval()
            print(f"  [LLM Brain] Ready in {time.perf_counter() - t0:.2f}s ({self._device}, {dtype})!", flush=True)
            return True
        except Exception as e:
            print(f"  [LLM Brain] Local Qwen load skipped ({type(e).__name__}: {e})", flush=True)
            self._tok = None
            self._model = None
            return False

    def _build_user_prompt(self, instruction: str, scene_graph: dict[str, Any]) -> str:
        sg_compact = json.dumps(scene_graph, ensure_ascii=False, indent=2)
        return (
            f"Current Semantic Scene Graph:\n{sg_compact}\n\n"
            f"User Natural-Language Instruction:\n\"{instruction}\"\n\n"
            "Generate the validated JSON Task Graph now:"
        )

    def _call_local_qwen(self, instruction: str, scene_graph: dict[str, Any]) -> str:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._build_user_prompt(instruction, scene_graph)},
        ]
        prompt_text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok([prompt_text], return_tensors="pt").to(self._device)
        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self._tok.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        return self._tok.decode(gen_ids, skip_special_tokens=True)

    def _call_http_api(self, instruction: str, scene_graph: dict[str, Any]) -> str:
        user_msg = self._build_user_prompt(instruction, scene_graph)
        # Support Gemini native REST API if GEMINI_API_KEY without OPENAI_BASE_URL
        if os.environ.get("GEMINI_API_KEY") and not self.api_url and not os.environ.get("OPENAI_API_KEY"):
            gmodel = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={self.api_key}"
            body = {
                "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\n" + user_msg}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

        base = (self.api_url or "https://api.openai.com/v1").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        body = {
            "model": self.api_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _sanitize_and_validate(
        self,
        raw_obj: dict[str, Any],
        instruction: str,
        scene_graph: dict[str, Any],
        backend_name: str,
        latency_ms: float,
    ) -> TaskGraph:
        """Physics-safety validator: grounds LLM IDs to live scene_graph & enforces settle bridges."""
        surfaces = {s["id"]: s for s in scene_graph.get("surfaces", [])}
        objects = {o["id"]: o for o in scene_graph.get("objects", [])}
        surf_ids = list(surfaces.keys())
        obj_ids = list(objects.keys())
        default_obj = obj_ids[0] if obj_ids else None
        default_src = objects[default_obj].get("surface") if default_obj else (surf_ids[0] if surf_ids else None)
        default_dst = next((sid for sid in surf_ids if sid != default_src), default_src)

        def _match_surface(val: str | None, fallback: str | None) -> str | None:
            if not val:
                return fallback
            if val in surfaces:
                return val
            vl = str(val).lower()
            for sid, s in surfaces.items():
                if vl == sid.lower() or vl in sid.lower() or sid.lower() in vl:
                    return sid
                for alias in s.get("aliases", []):
                    if alias.lower() in vl or vl in alias.lower():
                        return sid
            return fallback

        def _match_object(val: str | None, fallback: str | None) -> str | None:
            if not val:
                return fallback
            if val in objects:
                return val
            vl = str(val).lower()
            for oid, o in objects.items():
                if vl == oid.lower() or vl in oid.lower() or oid.lower() in vl:
                    return oid
                for alias in o.get("aliases", []):
                    if alias.lower() in vl or vl in alias.lower():
                        return oid
            return fallback

        def _match_clip(val: str | None) -> str:
            if val in AVAILABLE_SKILLS:
                return str(val)
            vl = str(val or "").lower()
            for k in AVAILABLE_SKILLS:
                if vl and (vl in k or k in vl):
                    return k
            if any(w in vl for w in ("wave", "greet", "挥")):
                return "kimodo_wave"
            if any(w in vl for w in ("squat", "crouch", "蹲")):
                return "kimodo_squat"
            if any(w in vl for w in ("box", "punch", "拳")):
                return "kimodo_boxing"
            if any(w in vl for w in ("taiji", "tai", "太极")):
                return "hybrik_taiji"
            if any(w in vl for w in ("dance", "舞")):
                return "hybrik_dance"
            if any(w in vl for w in ("run", "sprint", "跑")):
                return "ai4anim_run"
            if any(w in vl for w in ("jog", "慢跑")):
                return "kimodo_jog"
            if any(w in vl for w in ("big", "大步")):
                return "ai4anim_bigsteps"
            if any(w in vl for w in ("walk", "走")):
                return "ai4anim_walk"
            return "ai4anim_idle"

        raw_nodes = raw_obj.get("nodes", [])
        if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
            return self._rule_fallback(instruction, scene_graph, latency_ms)

        nodes: list[SkillNode] = []
        current_box_surface = default_src
        for i, rn in enumerate(raw_nodes):
            if not isinstance(rn, dict):
                continue
            stype = str(rn.get("skill_type", "settle")).lower()
            if stype in ("pick", "carry", "place", "move_object", "relocate"):
                stype = "pick_carry_place"
            if stype not in VALID_SKILL_TYPES:
                stype = "perform_skill" if rn.get("clip") else "settle"

            nid = str(rn.get("id") or f"n{i + 1}")
            deps = [nodes[-1].id] if nodes else []
            settle_s = float(np.clip(float(rn.get("settle_after_s", 0.65) or 0.65), 0.45, 2.0))

            if stype == "navigate":
                gs = _match_surface(rn.get("goal_surface"), current_box_surface or default_dst)
                gait = "run" if str(rn.get("gait", "walk")).lower() in ("run", "sprint", "fast") else "walk"
                nodes.append(SkillNode(
                    id=nid, skill_type="navigate",
                    label=str(rn.get("label") or f"Navigate({gait}) -> {gs}"),
                    goal_surface=gs, gait=gait, settle_after_s=0.45, depends_on=deps,
                ))
            elif stype == "pick_carry_place":
                tobj = _match_object(rn.get("target_object"), default_obj)
                ss = _match_surface(rn.get("src_surface"), current_box_surface)
                gs = _match_surface(rn.get("goal_surface"), default_dst)
                if gs == ss and len(surf_ids) >= 2:
                    gs = next((sid for sid in surf_ids if sid != ss), gs)
                tq = str(rn.get("target_query") or (objects[tobj]["query"] if tobj in objects else "red box"))
                gq = str(rn.get("goal_query") or (surfaces[gs]["query"] if gs in surfaces else "target platform"))
                nodes.append(SkillNode(
                    id=nid, skill_type="pick_carry_place",
                    label=str(rn.get("label") or f"PickCarryPlace({tobj}: {ss} -> {gs})"),
                    target_object=tobj, src_surface=ss, goal_surface=gs,
                    settle_after_s=max(settle_s, 0.80), depends_on=deps,
                    target_query=tq, goal_query=gq,
                ))
                current_box_surface = gs
            elif stype == "perform_skill":
                clip = _match_clip(rn.get("clip"))
                dur = float(np.clip(float(rn.get("duration_s", 2.8) or 2.8), 1.6, 4.5))
                if clip in ("kimodo_boxing", "hybrik_dance", "kimodo_squat"):
                    settle_s = max(settle_s, 0.80)
                nodes.append(SkillNode(
                    id=nid, skill_type="perform_skill",
                    label=str(rn.get("label") or f"Skill({clip})"),
                    clip=clip, duration_s=dur, settle_after_s=settle_s, depends_on=deps,
                ))
            elif stype == "inspect":
                tq = str(rn.get("target_query") or "room objects")
                nodes.append(SkillNode(
                    id=nid, skill_type="inspect",
                    label=str(rn.get("label") or f"Inspect({tq})"),
                    target_query=tq, duration_s=1.2, settle_after_s=0.5, depends_on=deps,
                ))
            else:
                nodes.append(SkillNode(
                    id=nid, skill_type="settle",
                    label=str(rn.get("label") or "Settle(ai4anim_idle)"),
                    clip="ai4anim_idle", duration_s=float(np.clip(float(rn.get("duration_s", 1.2) or 1.2), 0.5, 5.0)),
                    settle_after_s=0.5, depends_on=deps,
                ))

        # Deduplicate back-to-back identical pick_carry_place calls accidentally split by LLM
        dedup: list[SkillNode] = []
        for nd in nodes:
            if dedup and dedup[-1].skill_type == "pick_carry_place" and nd.skill_type == "pick_carry_place" and dedup[-1].goal_surface == nd.goal_surface:
                continue
            dedup.append(nd)

        return TaskGraph(
            instruction=instruction,
            intent_summary=str(raw_obj.get("intent_summary") or instruction[:60]),
            reasoning=str(raw_obj.get("reasoning") or "Decomposed via LLM Task-Graph Planner."),
            backend=backend_name,
            latency_ms=latency_ms,
            nodes=dedup,
        )

    def _rule_fallback(self, instruction: str, scene_graph: dict[str, Any], latency_ms: float = 0.2) -> TaskGraph:
        """Deterministic offline fallback when neither local LLM nor cloud API is active."""
        low = instruction.lower()
        surfaces = {s["id"]: s for s in scene_graph.get("surfaces", [])}
        objects = {o["id"]: o for o in scene_graph.get("objects", [])}
        surf_ids = list(surfaces.keys())
        obj_ids = list(objects.keys())
        def_obj = obj_ids[0] if obj_ids else None
        def_src = objects[def_obj].get("surface") if def_obj else (surf_ids[0] if surf_ids else None)

        # Find best destination surface by alias match
        dst_surf = None
        for sid, s in surfaces.items():
            if sid == def_src:
                continue
            if any(a.lower() in low for a in s.get("aliases", [])):
                dst_surf = sid
                break
        if dst_surf is None:
            dst_surf = next((sid for sid in surf_ids if sid != def_src), def_src)

        nodes: list[SkillNode] = []
        clauses = [c.strip() for c in re.split(r"[，,。；;、—–]|然后|接着|再|最后|并|and then|then|after that", instruction) if c.strip()]
        idx = 1
        for cl in clauses:
            cl_l = cl.lower()
            deps = [nodes[-1].id] if nodes else []
            if any(k in cl_l for k in ("快跑", "跑", "sprint", "run to", "dash")):
                nodes.append(SkillNode(f"n{idx}", "navigate", f"FastRun -> {def_src}", goal_surface=def_src, gait="run", settle_after_s=0.45, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("搬", "拿", "放", "送", "移", "端", "提", "pick", "carry", "move", "haul", "deliver", "place", "relocate", "grab", "fetch", "bring", "put", "set it", "set the", "transfer")):
                # Match specific object mentioned in clause if any
                obj_pick = def_obj
                for oid, o in objects.items():
                    if any(a.lower() in cl_l for a in o.get("aliases", [])):
                        obj_pick = oid
                        break
                src_pick = objects[obj_pick].get("surface") if obj_pick in objects else def_src
                dst_pick = dst_surf
                for sid, s in surfaces.items():
                    if sid != src_pick and any(a.lower() in cl_l for a in s.get("aliases", [])):
                        dst_pick = sid
                        break
                tq = objects[obj_pick]["query"] if obj_pick in objects else "red box"
                gq = surfaces[dst_pick]["query"] if dst_pick in surfaces else "target platform"
                nodes.append(SkillNode(f"n{idx}", "pick_carry_place", f"PickCarryPlace({obj_pick}: {src_pick}->{dst_pick})", target_object=obj_pick, src_surface=src_pick, goal_surface=dst_pick, settle_after_s=0.80, depends_on=deps, target_query=tq, goal_query=gq)); idx += 1
            elif any(k in cl_l for k in ("挥手", "打招呼", "招手", "wave", "greet", "hello", "hi ")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(kimodo_wave)", clip="kimodo_wave", duration_s=2.4, settle_after_s=0.65, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("深蹲", "蹲", "squat", "crouch")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(kimodo_squat)", clip="kimodo_squat", duration_s=3.0, settle_after_s=0.80, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("拳", "boxing", "punch")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(kimodo_boxing)", clip="kimodo_boxing", duration_s=2.2, settle_after_s=0.80, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("太极", "taiji", "tai chi")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(hybrik_taiji)", clip="hybrik_taiji", duration_s=2.8, settle_after_s=0.70, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("舞", "dance", "celebrat", "庆祝")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(hybrik_dance)", clip="hybrik_dance", duration_s=2.0, settle_after_s=0.80, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("看", "观察", "扫描", "inspect", "look", "scan")):
                nodes.append(SkillNode(f"n{idx}", "inspect", "Inspect(160deg Fisheye)", target_query="room objects", duration_s=1.2, settle_after_s=0.5, depends_on=deps)); idx += 1
            elif any(k in cl_l for k in ("视频", "走", "walk")):
                nodes.append(SkillNode(f"n{idx}", "perform_skill", "Skill(ai4anim_walk)", clip="ai4anim_walk", duration_s=2.2, settle_after_s=0.65, depends_on=deps)); idx += 1
        if not nodes:
            nodes.append(SkillNode("n1", "settle", "Settle(ai4anim_idle)", clip="ai4anim_idle", duration_s=1.5, settle_after_s=0.5))
        return TaskGraph(instruction, instruction[:60], "Compiled via offline rule fallback.", "rule_fallback", latency_ms, nodes)

    def plan(self, instruction: str, scene_graph: dict[str, Any]) -> TaskGraph:
        """Parse arbitrary Chinese/English NL into a physics-validated Task Graph."""
        t0 = time.perf_counter()
        raw_text = ""
        used_backend = self.active_backend
        try:
            if self.active_backend == "api":
                raw_text = self._call_http_api(instruction, scene_graph)
            elif self._model is not None and self._tok is not None:
                raw_text = self._call_local_qwen(instruction, scene_graph)
            else:
                return self._rule_fallback(instruction, scene_graph, (time.perf_counter() - t0) * 1000.0)
        except Exception as e:
            print(f"  [LLM Brain] Inference error ({e}); using offline rule fallback.", flush=True)
            return self._rule_fallback(instruction, scene_graph, (time.perf_counter() - t0) * 1000.0)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        parsed = _extract_json_object(raw_text)
        if parsed is None:
            print("  [LLM Brain] Non-JSON LLM response; using offline rule fallback.", flush=True)
            return self._rule_fallback(instruction, scene_graph, lat_ms)
        return self._sanitize_and_validate(parsed, instruction, scene_graph, used_backend, lat_ms)


# Helper to avoid numpy import overhead before validation
import numpy as np  # noqa: E402
