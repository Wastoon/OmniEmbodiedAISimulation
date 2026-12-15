"""Grasp-Affordance-Aware Real LLM Task-Graph Planner (`Qwen/Qwen2.5-1.5B-Instruct` + Deterministic
Multi-Clause Fallback) with Bidirectional DexGraspAnything Affordance & Failure Re-Planning Interface!

Bidirectional Architecture:
  1. Bottom-Up (DexGraspAnything -> LLM Catalog):
     `audit_scene_grasp_affordances()` injects physical arm-reachability (`reachable_for_true_contact`),
     table-edge docking distance (`dock_dist_m`), and feasible Inspire 5-finger grasp modes
     (`single_hand_pinch` vs `bimanual_power_wrap`) directly into the LLM's Room Entity Catalog!
  2. Top-Down (LLM -> DexGraspAnything Executor):
     The LLM explicitly plans semantic grasp parameters (`grasp_mode`, `hand`) per manipulation node
     and avoids issuing physically impossible teleport grasps on arm-unreachable objects!
  3. Closed-Loop Failure Re-Planning (`replan_on_grasp_failure`):
     When the pure-physics executor reports `PURE_PHYSICS_LIFT_SLIPPED` or `GRASP_UNREACHABLE_FOR_TRUE_CONTACT`,
     the planner automatically upgrades `single_hand_pinch -> bimanual_power_wrap` or reroutes to an
     edge-reachable alternative!
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))


SYSTEM_PROMPT = """You are a grasp-affordance-aware embodied humanoid task-graph planner for a Unitree G1 (29-DoF + Inspire 5-finger dexterous hands) in a 3D room.
Convert the user's instruction into an EXACT ordered JSON array of atomic actions using ONLY entity IDs from the provided Room Entity Catalog.

Allowed action objects:
1. {"action": "explore_find", "target_id": "<entity_id>", "query": "<short visual query>"}
2. {"action": "in_situ_pick_carry_place", "target_id": "<interactive_entity_id>", "dest_surface_id": "<surface_id>", "grasp_mode": "single_hand_pinch|bimanual_power_wrap", "hand": "right|left|both"}
3. {"action": "push_object", "target_id": "<interactive_entity_id>", "push_dist_m": 0.16}
4. {"action": "touch_in_situ", "target_id": "<entity_id>"}
5. {"action": "inspect_in_situ", "target_id": "<entity_id>"}
6. {"action": "perform_humoto_skill", "skill_name": "humoto_vase_grasp_transfer|humoto_mug_power_grasp|humoto_table_touch_grasp"}
7. {"action": "perform_skill", "clip": "ai4anim_wave|celebrate|kimodo_squat|kimodo_punch"}

Grasp-Affordance Rules:
- Check each object's `true_contact_reachable` and `recommended_grasp_mode` in the catalog!
- For narrow objects (<=12.5cm), use `"grasp_mode": "single_hand_pinch", "hand": "right"`.
- For wider objects (>12.5cm vases/decanters/boxes/bowls), use `"grasp_mode": "bimanual_power_wrap", "hand": "both"`.
- Prefer objects with `true_contact_reachable=True` (table-edge dock <= 0.52m).
- Keep output concise (2 to 6 actions). NEVER repeat the same explore_find target twice!
- Output ONLY a valid JSON array with no markdown or commentary."""


class LLMTaskGraphPlanner:
    """Grasp-Affordance-Aware LLM Task-Graph Planner with DexGraspAnything feedback & failure replanning."""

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

    def _build_catalog_summary(self, scene: dict[str, Any], affordances: dict[str, dict[str, Any]] | None = None) -> str:
        lines = ["SURFACES (reachable placement tables/bars):"]
        for s in scene.get("surfaces", [])[:8]:
            if s.get("approach", {}).get("reachable", False):
                lines.append(f"  - id={s['id']} cat={s['category']} center={s['center']} top_z={s['top_z']}m")
        lines.append("INTERACTIVE_OBJECTS (with DexGraspAnything physical affordance & arm reachability):")
        for o in scene.get("interactive_objects", [])[:16]:
            if o.get("approach", {}).get("reachable", False):
                af = (affordances or {}).get(o["id"])
                if af:
                    lines.append(
                        f"  - id={o['id']} cat={o['category']} size={af['size_m']}m "
                        f"true_contact_reachable={af['reachable_for_true_contact']} dock_dist={af['dock_dist_m']}m "
                        f"recommended_grasp_mode={af['recommended_grasp_mode']} hand={af['recommended_hand']} status={af['reach_status']}"
                    )
                else:
                    lines.append(f"  - id={o['id']} cat={o['category']} center={o['center']} size={o['size_m']}m")
        lines.append("LANDMARKS (reachable landmarks/toys/plants/furniture):")
        for lm in scene.get("scene_landmarks", [])[:10]:
            if lm.get("approach", {}).get("reachable", False):
                lines.append(f"  - id={lm['id']} cat={lm['category']} center={lm['center']}")
        return "\n".join(lines)

    def _resolve_plan_entities(
        self,
        raw_actions: list[dict[str, Any]],
        scene: dict[str, Any],
        affordances: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        from w16_open_scene_agent import _all_scene_entities

        ent_map = {e["id"]: e for e in _all_scene_entities(scene)}
        surf_map = {s["id"]: dict(s, _kind="surface") for s in scene.get("surfaces", [])}
        resolved: list[dict[str, Any]] = []
        for a in raw_actions:
            atype = a.get("action", "")
            if atype in ("explore_find", "touch_in_situ", "inspect_in_situ", "navigate_to", "push_object"):
                tid = a.get("target_id", "")
                if tid in ent_map:
                    item = {"action": atype, "entity": ent_map[tid], "query": a.get("query", ent_map[tid]["category"])}
                    if atype == "push_object":
                        item["push_dist_m"] = float(a.get("push_dist_m", 0.16))
                    resolved.append(item)
            elif atype == "in_situ_pick_carry_place":
                tid = a.get("target_id", "")
                did = a.get("dest_surface_id", "")
                if tid in ent_map and did in surf_map:
                    af = (affordances or {}).get(tid, {})
                    gmode = a.get("grasp_mode") or af.get("recommended_grasp_mode", "bimanual_power_wrap")
                    ghand = a.get("hand") or ("both" if gmode == "bimanual_power_wrap" else "right")
                    resolved.append({
                        "action": atype,
                        "entity": ent_map[tid],
                        "dest_surface": surf_map[did],
                        "grasp_mode": gmode,
                        "hand": ghand,
                        "affordance": af,
                    })
            elif atype == "perform_skill":
                resolved.append({"action": atype, "clip": a.get("clip", "ai4anim_wave")})
            elif atype == "perform_humoto_skill":
                resolved.append({"action": atype, "skill_name": a.get("skill_name", "humoto_vase_grasp_transfer")})
            elif atype == "relative_walk":
                resolved.append({"action": atype, "dist_m": float(a.get("dist_m", 1.2))})
            elif atype == "relative_turn":
                resolved.append({"action": atype, "delta_deg": float(a.get("delta_deg", 90.0))})
        return resolved

    def _enrich_actions_with_affordances(
        self,
        actions: list[dict[str, Any]],
        affordances: dict[str, dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Attach DexGraspAnything physical affordance & grasp_mode metadata to every pick action!"""
        if not affordances:
            return actions
        out = []
        for a in actions:
            a2 = dict(a)
            if a2.get("action") == "in_situ_pick_carry_place" and "entity" in a2:
                eid = a2["entity"]["id"]
                af = affordances.get(eid)
                if af:
                    a2.setdefault("grasp_mode", af["recommended_grasp_mode"])
                    a2.setdefault("hand", af["recommended_hand"])
                    a2["affordance"] = af
            out.append(a2)
        return out

    def plan(
        self,
        prompt: str,
        scene: dict[str, Any],
        affordances: dict[str, dict[str, Any]] | None = None,
        last_entity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from w16_open_scene_agent import parse_open_instruction

        if self._ensure_local_qwen():
            try:
                import torch

                catalog = self._build_catalog_summary(scene, affordances=affordances)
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
                    resolved = self._resolve_plan_entities(raw_acts, scene, affordances=affordances)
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
                            "backend": f"LLMTaskGraphPlanner({self.model_name}+DexGraspAffordance)",
                            "raw_llm_json": raw_acts,
                            "actions": self._enrich_actions_with_affordances(dedup, affordances),
                        }
            except Exception as e:
                print(f"  [LLMTaskGraphPlanner] LLM parse fallback ({e})", flush=True)

        # Deterministic Multi-Clause Fallback enriched with DexGraspAnything affordances!
        fb = parse_open_instruction(prompt, scene, use_llm=False, last_entity=last_entity)
        fb["actions"] = self._enrich_actions_with_affordances(fb["actions"], affordances)
        fb["backend"] = "OpenScenePlannerV2(MultiClause+DexGraspAffordance)"
        return fb

    def replan_on_grasp_failure(
        self,
        original_plan: dict[str, Any],
        failed_action: dict[str, Any],
        failure_report: dict[str, Any],
        scene: dict[str, Any],
        affordances: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Closed-loop bottom-up DexGraspAnything -> LLM recovery replanner!

        Handles two canonical physical manipulation failures automatically:
          1. `PURE_PHYSICS_LIFT_SLIPPED` on `single_hand_pinch` -> upgrades to `bimanual_power_wrap` (`hand='both'`).
          2. `GRASP_UNREACHABLE_FOR_TRUE_CONTACT` (e.g., center of armchair-blocked table) -> selects the
             closest edge-reachable object (`reachable_for_true_contact=True`) of matching/fallback category!
        """
        fcode = failure_report.get("failure_code", "")
        new_action = dict(failed_action)
        recovery_note = ""

        if fcode == "PURE_PHYSICS_LIFT_SLIPPED" and failed_action.get("grasp_mode") == "single_hand_pinch":
            new_action["grasp_mode"] = "bimanual_power_wrap"
            new_action["hand"] = "both"
            recovery_note = "Upgraded slipped single_hand_pinch -> bimanual_power_wrap (both Inspire 5-finger hands)."
        elif fcode == "GRASP_UNREACHABLE_FOR_TRUE_CONTACT":
            orig_ent = failed_action["entity"]
            reach_cands = [
                o for o in scene.get("interactive_objects", [])
                if affordances.get(o["id"], {}).get("reachable_for_true_contact", False)
            ]
            # Prefer same category first, else closest edge-reachable object
            same_cat = [o for o in reach_cands if o["category"] == orig_ent["category"]]
            pick_pool = same_cat if same_cat else reach_cands
            if pick_pool:
                pick_pool.sort(key=lambda o: affordances[o["id"]]["dock_dist_m"])
                alt = pick_pool[0]
                af_alt = affordances[alt["id"]]
                new_action["entity"] = alt
                new_action["grasp_mode"] = af_alt["recommended_grasp_mode"]
                new_action["hand"] = af_alt["recommended_hand"]
                new_action["affordance"] = af_alt
                recovery_note = (
                    f"Target '{orig_ent['id']}' physically unreachable ({failure_report.get('reason')}); "
                    f"rerouted to edge-reachable '{alt['id']}' (dock={af_alt['dock_dist_m']}m, mode={af_alt['recommended_grasp_mode']})."
                )
        return {
            "replanned": bool(recovery_note),
            "failure_code": fcode,
            "recovery_note": recovery_note or f"No automatic recovery for {fcode}",
            "updated_action": new_action,
        }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled_scene", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--no_llm", action="store_true")
    a = ap.parse_args()
    cdir = Path(a.compiled_scene)
    sc = json.loads((cdir / "compiled_scene.json").read_text())
    from dexgrasp_inspire_solver import audit_scene_grasp_affordances
    from esdf_navigator import ESDFMap

    aff = audit_scene_grasp_affordances(cdir, ESDFMap(cdir))
    pl = LLMTaskGraphPlanner(use_local_qwen=not a.no_llm).plan(a.prompt, sc, affordances=aff)
    print("BACKEND:", pl["backend"])
    for act in pl["actions"]:
        print(" ", act["action"], act.get("entity", {}).get("id", act.get("clip", act.get("skill_name", ""))),
              f"mode={act.get('grasp_mode')} hand={act.get('hand')} reach={act.get('affordance', {}).get('reachable_for_true_contact')}")
