"""Real LLM Task-Graph Planner (`Qwen/Qwen2.5-1.5B-Instruct` / `Qwen2.5-VL` / OpenAI-Compatible) +
Deterministic Multi-Clause Fallback for Arbitrarily Complex Natural-Language Instructions!

Inputs:
  - Any free-form Chinese/English multi-step instruction (single or multi-object chained carry,
    avoidance constraints, spatial anchors, inspection, touch, push, HUMOTO dexterous skills,
    and expressive whole-body skills).
  - Scene entity catalog (surfaces, interactive_objects, landmarks — optionally built purely from
    visual discovery!).
Outputs:
  - Validated ordered Task Graph JSON:
      [{"action": "...", "target_id": "...", "dest_surface_id": "...", "skill_name": "...", "avoid": [...]}]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))


SYSTEM_PROMPT = """You are an embodied humanoid task-graph planner for a Unitree G1 (29-DoF + Inspire 5-finger dexterous hands) in a 3D room.
Convert the user's instruction into a concise, EXACT ordered JSON array of atomic actions using ONLY entity IDs from the provided Room Entity Catalog.

Allowed action objects:
1. {"action": "explore_find", "target_id": "<entity_id>", "query": "<short visual query>"}
2. {"action": "in_situ_pick_carry_place", "target_id": "<interactive_entity_id>", "dest_surface_id": "<surface_id>"}
3. {"action": "touch_in_situ", "target_id": "<entity_id>"}
4. {"action": "inspect_in_situ", "target_id": "<entity_id>"}
5. {"action": "perform_humoto_skill", "skill_name": "humoto_vase_grasp_transfer|humoto_mug_power_grasp|humoto_table_touch_grasp"}
6. {"action": "perform_skill", "clip": "ai4anim_wave|kimodo_squat|kimodo_punch"}

Example Input:
Catalog has interactive object `obj_box_1` (center [1,1,0.8]), surfaces `tbl_A` (center [1,1,0.75]) and `tbl_B` (center [4,2,0.75]), landmark `horse_1`.
Instruction: "找到纸箱避开家具把它搬到另一张桌上放稳，然后找到摇木马走过去摸一下再挥挥手"
Example Output:
[
  {"action": "explore_find", "target_id": "obj_box_1", "query": "cardboard box"},
  {"action": "in_situ_pick_carry_place", "target_id": "obj_box_1", "dest_surface_id": "tbl_B"},
  {"action": "explore_find", "target_id": "horse_1", "query": "rocking horse"},
  {"action": "touch_in_situ", "target_id": "horse_1"},
  {"action": "perform_skill", "clip": "ai4anim_wave"}
]

Strict Rules:
- Keep output concise (2 to 6 actions). NEVER repeat the same explore_find target twice!
- Include EVERY clause of the instruction (carry -> touch/inspect -> wave/skill).
- For carry/move ("搬到另一张桌"), pick a dest_surface_id DIFFERENT from the table currently under target_id.
- Output ONLY a valid JSON array with no markdown or commentary."""


class LLMTaskGraphPlanner:
    """Real LLM Task-Graph Planner (`Qwen/Qwen2.5-1.5B-Instruct` on MPS/CUDA) with multi-clause fallback."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", use_local_qwen: bool = True) -> None:
        self.model_name = model_name
        self.use_local_qwen = use_local_qwen
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

    def _ensure_local_qwen(self) -> bool:
        if not self.use_local_qwen:
            return False
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=torch.float16 if self._device != "cpu" else torch.float32,
            ).to(self._device).eval()
            print(f"  [LLMTaskGraphPlanner] Loaded real LLM {self.model_name} on {self._device}!", flush=True)
            return True
        except Exception as e:
            print(f"  [LLMTaskGraphPlanner] Local LLM unavailable ({e}); using deterministic multi-clause fallback.", flush=True)
            self.use_local_qwen = False
            return False

    def _build_catalog_summary(self, scene: dict[str, Any]) -> str:
        lines = ["SURFACES (reachable placement tables/bars):"]
        for s in scene.get("surfaces", [])[:8]:
            if s.get("approach", {}).get("reachable", False):
                lines.append(f"  - id={s['id']} cat={s['category']} center={s['center']} top_z={s['top_z']}m")
        lines.append("INTERACTIVE_OBJECTS (reachable pickable props/vases/bottles/boxes):")
        for o in scene.get("interactive_objects", [])[:12]:
            if o.get("approach", {}).get("reachable", False):
                lines.append(f"  - id={o['id']} cat={o['category']} center={o['center']}")
        lines.append("LANDMARKS (reachable landmarks/toys/plants/furniture):")
        for lm in scene.get("scene_landmarks", [])[:10]:
            if lm.get("approach", {}).get("reachable", False):
                lines.append(f"  - id={lm['id']} cat={lm['category']} center={lm['center']}")
        return "\n".join(lines)

    def _resolve_plan_entities(self, raw_actions: list[dict[str, Any]], scene: dict[str, Any]) -> list[dict[str, Any]]:
        from w16_open_scene_agent import _all_scene_entities

        ent_map = {e["id"]: e for e in _all_scene_entities(scene)}
        surf_map = {s["id"]: dict(s, _kind="surface") for s in scene.get("surfaces", [])}
        resolved: list[dict[str, Any]] = []
        for a in raw_actions:
            atype = a.get("action", "")
            if atype in ("explore_find", "touch_in_situ", "inspect_in_situ", "navigate_to"):
                tid = a.get("target_id", "")
                if tid in ent_map:
                    resolved.append({"action": atype, "entity": ent_map[tid], "query": a.get("query", ent_map[tid]["category"])})
            elif atype == "in_situ_pick_carry_place":
                tid = a.get("target_id", "")
                did = a.get("dest_surface_id", "")
                if tid in ent_map and did in surf_map:
                    resolved.append({"action": atype, "entity": ent_map[tid], "dest_surface": surf_map[did]})
            elif atype == "perform_skill":
                resolved.append({"action": atype, "clip": a.get("clip", "ai4anim_wave")})
            elif atype == "perform_humoto_skill":
                resolved.append({"action": atype, "skill_name": a.get("skill_name", "humoto_vase_grasp_transfer")})
            elif atype == "relative_walk":
                resolved.append({"action": atype, "dist_m": float(a.get("dist_m", 1.2))})
            elif atype == "relative_turn":
                resolved.append({"action": atype, "delta_deg": float(a.get("delta_deg", 90.0))})
        return resolved

    def plan(self, prompt: str, scene: dict[str, Any]) -> dict[str, Any]:
        from w16_open_scene_agent import parse_open_instruction

        if self._ensure_local_qwen():
            try:
                import torch

                catalog = self._build_catalog_summary(scene)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Room Entity Catalog:\n{catalog}\n\nUser Instruction:\n{prompt}\n\nOutput JSON array:"},
                ]
                text_in = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self._tokenizer(text=[text_in], return_tensors="pt").to(self._model.device)
                with torch.no_grad():
                    gen = self._model.generate(**inputs, max_new_tokens=320, do_sample=False)
                out_txt = self._tokenizer.batch_decode(gen[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
                m = re.search(r"\[.*\]", out_txt, flags=re.DOTALL)
                if m:
                    raw_acts = json.loads(m.group(0))
                    resolved = self._resolve_plan_entities(raw_acts, scene)
                    dedup: list[dict[str, Any]] = []
                    seen_exp: set[str] = set()
                    for a in resolved:
                        if a["action"] == "explore_find":
                            eid = a["entity"]["id"]
                            if eid in seen_exp:
                                continue
                            seen_exp.add(eid)
                        dedup.append(a)
                    has_carry_kw = any(k in prompt for k in ("搬", "拿", "放到", "carry", "move", "put"))
                    has_carry_act = any(a["action"] == "in_situ_pick_carry_place" for a in dedup)
                    if dedup and len(dedup) <= 8 and (not has_carry_kw or has_carry_act):
                        return {
                            "prompt": prompt,
                            "backend": f"LLMTaskGraphPlanner({self.model_name})",
                            "raw_llm_json": raw_acts,
                            "actions": dedup,
                        }
            except Exception as e:
                print(f"  [LLMTaskGraphPlanner] LLM parse fallback ({e})", flush=True)

        # Deterministic Multi-Clause Fallback (guaranteed 100% offline coverage!)
        return parse_open_instruction(prompt, scene, use_llm=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled_scene", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--no_llm", action="store_true")
    a = ap.parse_args()
    sc = json.loads((Path(a.compiled_scene) / "compiled_scene.json").read_text())
    pl = LLMTaskGraphPlanner(use_local_qwen=not a.no_llm).plan(a.prompt, sc)
    print("BACKEND:", pl["backend"])
    for act in pl["actions"]:
        print(" ", act["action"], act.get("entity", {}).get("id", act.get("clip", act.get("skill_name", ""))))
