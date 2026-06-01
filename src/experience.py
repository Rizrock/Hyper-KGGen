import json
import copy
import os
import re
from typing import Any, Dict, List
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from prompts import (
    REFLECTION_CASE_CRITIQUE_TEMPLATE,
    BATCH_EXPERIENCE_UPDATE_TEMPLATE,
)

class ExperienceUpdater:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-5-mini", 
            temperature=0.5, 
            base_url=os.getenv("OPENAI_BASE_URL")
        )

    def run(
        self, 
        rollouts: List[Dict], 
        experiences: Dict[str, Dict], 
        save_dir: str, 
        max_workers: int = 16,
        max_operations: int = 1
    ) -> Dict[str, Dict]:
        """
        Main pipeline for experience learning from rollouts.
        
        Args:
            rollouts: List of rollout data from relation extraction
            experiences: Existing experience pool {id: {"trigger": ..., "action": ...}}
            save_dir: Directory to save intermediate results
            max_workers: Number of parallel workers
            
        Returns:
            Updated experience pool {id: {"trigger": ..., "action": ...}}
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Find critique relations (hard cases + reflection cases)
        critique_relations = self._find_critique_relations(rollouts)
        print(f"Found {len(critique_relations['hard_cases'])} hard cases")
        print(f"Found {len(critique_relations['reflection_cases'])} reflection cases")
        
        # Save critique relations
        with open(os.path.join(save_dir, "critique_relations.json"), "w", encoding="utf-8") as f:
            json.dump(critique_relations, f, ensure_ascii=False, indent=2)
        
        # 2. Generate experiences from reflection cases
        reflection_experiences = self._critique_reflection_cases(
            reflection_cases=critique_relations["reflection_cases"],
            save_dir=save_dir,
            max_workers=max_workers
        )
        
        # 3. Batch update experiences
        new_experiences = self._batch_update(
            experiences=experiences,
            new_experiences=reflection_experiences,
            save_dir=save_dir
        )
        
        # 4. Reassign experience IDs (E0, E1, E2, ...)
        final_experiences = {
            f"E{i}": exp for i, exp in enumerate(new_experiences.values())
        }
        
        # Save final experiences
        with open(os.path.join(save_dir, "experiences.json"), "w", encoding="utf-8") as f:
            json.dump(final_experiences, f, ensure_ascii=False, indent=2)
            
        return final_experiences

    def _find_critique_relations(self, rollouts: List[Dict[str, Any]]) -> Dict[str, Any]: 
        def _extract_relevant_info(rollout: Dict, gt_idx: int) -> Dict:
            matched_info = rollout["match_details"].get("matched_info", [])
            pred_idx = None
            for m in matched_info:
                if m["best_gold_idx"] == gt_idx:
                    pred_idx = m["pred_idx"]
                    break
            
            trajectories = rollout.get("reasoning_trajectory", [])
            predicted = rollout.get("predicted_edges", [])
            
            return {
                "reasoning_trajectory": trajectories[pred_idx] if pred_idx is not None and pred_idx < len(trajectories) else None,
                "predicted_edge": predicted[pred_idx] if pred_idx is not None and pred_idx < len(predicted) else None
            }
        
        text_to_rollouts = defaultdict(list)
        for r in rollouts:
            if r.get("skipped") or r.get("error") or "match_details" not in r:
                continue
            text_to_rollouts[r["text"]].append(r)
        
        hard_cases = []
        reflection_cases = []
        
        for text, group in text_to_rollouts.items():
            groundtruth = group[0]["groundtruth"]
            
            gt_miss_count = defaultdict(int)
            for r in group:
                for u in r["match_details"].get("unmatched_info", []):
                    gt_miss_count[u["idx"]] += 1
            
            for gt_idx, miss_count in gt_miss_count.items():
                gt_item = groundtruth[gt_idx]
                case_info = {"text": text, "gt_idx": gt_idx, "gt": gt_item}
                
                if miss_count == len(group):
                    hard_cases.append(case_info)
                else:
                    success_info = None
                    for r in group:
                        missed_idxs = {u["idx"] for u in r["match_details"].get("unmatched_info", [])}
                        if gt_idx not in missed_idxs:
                            success_info = _extract_relevant_info(r, gt_idx)
                            break
                    
                    if success_info and success_info["reasoning_trajectory"]:
                        reflection_cases.append({
                            **case_info,
                            "success": success_info,
                        })

        return {
            "hard_cases": hard_cases,
            "reflection_cases": reflection_cases,
        }

    def _critique_reflection_cases(
        self,
        reflection_cases: List[Dict],
        save_dir: str,
        max_workers: int = 16
    ) -> List[str]:
        filename = os.path.join(save_dir, "reflection_experiences.json")
        if os.path.exists(filename):
            with open(filename, encoding="utf-8") as f:
                results = json.load(f)
                print(f"Reflection experiences loaded from {filename}")
                return results
        
        def process(case: Dict) -> Dict:
            try:
                gt = case["gt"]
                success = case.get("success", {})
                
                pred_edge = success.get("predicted_edge", {})
                if isinstance(pred_edge, dict):
                    success_edge = json.dumps(pred_edge, ensure_ascii=False)
                else:
                    success_edge = str(pred_edge)
                
                prompt = REFLECTION_CASE_CRITIQUE_TEMPLATE.format(
                    text=case["text"],
                    nodes=gt.get("nodes", []),
                    type=gt.get("type", ""),
                    description=gt.get("description", ""),
                    success_reasoning=success.get("reasoning_trajectory", ""),
                    success_edge=success_edge
                )
                response = self.llm.invoke(prompt).content
                
                # 提取 <Insight> 标签中的 TRIGGER, ACTION
                insight_pattern = re.compile(r"<Insight>\s*(.*?)\s*</Insight>", re.DOTALL | re.IGNORECASE)
                insight_match = insight_pattern.search(response)
                if not insight_match:
                    return None
                
                insight_text = insight_match.group(1).strip()
                
                trigger_match = re.search(r"TRIGGER:\s*(.+?)(?=\nACTION:|$)", insight_text, re.DOTALL | re.IGNORECASE)
                action_match = re.search(r"ACTION:\s*(.+)", insight_text, re.DOTALL | re.IGNORECASE)
                
                if trigger_match and action_match:
                    return {
                        "trigger": trigger_match.group(1).strip(),
                        "action": action_match.group(1).strip(),
                    }
                return None
            except Exception as e:
                print(f"Warning: failed in reflection case critique, {e}")
                return None
        
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process, case): case for case in reflection_cases}
            for future in tqdm(as_completed(futures), total=len(reflection_cases), desc="Critiquing reflection cases"):
                result = future.result()
                if result:
                    results.append(result)
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        return results

    def _batch_update(
        self,
        experiences: Dict[str, Dict],
        new_experiences: List[Dict],
        save_dir: str,
        max_retries: int = 3
    ) -> Dict[str, Dict]:
        print("Batch updating experiences with LLM deduplication...")
        filename = os.path.join(save_dir, "batch_update.json")
        if os.path.exists(filename):
            with open(filename, encoding="utf-8") as f:
                results = json.load(f)
                print(f"Batch update loaded from {filename}")
                return results.get("final_experiences", {})
        
        valid_new = [exp for exp in new_experiences if exp is not None]
        
        if not valid_new:
            print("No new experiences to process")
            return experiences
        
        def _format_exp_for_llm(exp_id: str, exp_data: Dict) -> str:
            return (
                f"[{exp_id}] TRIGGER: {exp_data['trigger'].strip()}\n"
                f"    ACTION: {exp_data['action'].strip()}"
            )

        if experiences:
            formatted_existing = "\n".join([
                _format_exp_for_llm(exp_id, exp_data)
                for exp_id, exp_data in experiences.items()
            ])
        else:
            formatted_existing = "None (empty pool)"
        
        def _format_new_for_llm(i: int, exp: Dict) -> str:
            return (
                f"[{i}] TRIGGER: {exp['trigger'].strip()}\n"
                f"    ACTION: {exp['action'].strip()}"
            )

        formatted_new = "\n".join([
            _format_new_for_llm(i, exp)
            for i, exp in enumerate(valid_new)
        ])
        
        prompt = BATCH_EXPERIENCE_UPDATE_TEMPLATE.format(
            existing_experiences=formatted_existing,
            new_experiences=formatted_new
        )

        response = ""
        operations = []
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(prompt).content
                json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
                if json_match:
                    operations = json.loads(json_match.group(1))
                else:
                    operations = json.loads(response)
                break
            except Exception as e:
                print(f"Warning: attempt {attempt + 1} failed to parse batch update response: {e}")
        
        if not operations:
            raise ValueError("Failed to get valid operations from LLM for experience update")
        
        updated_experiences = copy.deepcopy(experiences)
        ids_to_delete = set()
        ids_merged = set()
        
        stats = {"add": 0, "merge": 0, "skip": 0, "delete": 0}
        
        for op in operations:
            operation = op.get("operation", "").upper()
            
            if operation == "ADD":
                exp_trigger = op.get("trigger", "")
                exp_action = op.get("action", "")
                if exp_trigger and exp_action:
                    new_id = f"E{len(updated_experiences)}"
                    updated_experiences[new_id] = {
                        "trigger": exp_trigger,
                        "action": exp_action
                    }
                    stats["add"] += 1
                    
            elif operation == "MERGE":
                exp_trigger = op.get("trigger", "")
                exp_action = op.get("action", "")
                merge_with_ids = op.get("merge_with_ids", [])
                
                if exp_trigger and exp_action:
                    for mid in merge_with_ids:
                        if mid in updated_experiences:
                            ids_merged.add(mid)

                    new_id = f"E{len(updated_experiences)}"
                    updated_experiences[new_id] = {
                        "trigger": exp_trigger,
                        "action": exp_action
                    }
                    stats["merge"] += 1
                    
            elif operation == "SKIP":
                stats["skip"] += 1
                
            elif operation == "DELETE":
                target_id = op.get("target_id", "")
                if target_id:
                    ids_to_delete.add(target_id)
                    stats["delete"] += 1
        
        all_ids_to_remove = ids_to_delete | ids_merged
        for exp_id in all_ids_to_remove:
            if exp_id in updated_experiences:
                del updated_experiences[exp_id]
        
        final_experiences = {
            f"E{i}": exp for i, exp in enumerate(updated_experiences.values())
        }
        
        print(f"Batch update stats: ADD={stats['add']}, MERGE={stats['merge']}, SKIP={stats['skip']}, DELETE={stats['delete']}")
        print(f"Experience pool: {len(experiences)} -> {len(final_experiences)}")
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump({
                "operations": operations,
                "stats": stats,
                "response": response,
                "final_experiences": final_experiences
            }, f, ensure_ascii=False, indent=2)
        
        return final_experiences


if __name__ == "__main__":
    def load_rollouts(rollout_filename: str) -> List[Dict]:
        """Load existing rollouts from file."""
        results = []
        if os.path.exists(rollout_filename):
            with open(rollout_filename, encoding="utf-8") as f:
                for line in f:
                    results.append(json.loads(line))
        return results
    
    # Load rollouts
    rollouts = load_rollouts("/home/dell/huangrizhuo/HyperKGC/train_re/results/multi_rollout_test/eval/rollouts.jsonl")
    print(f"Loaded {len(rollouts)} rollouts")
    
    # Initialize updater and run the pipeline
    updater = ExperienceUpdater()
    
    # Test _find_critique_relations
    critique_relations = updater._find_critique_relations(rollouts)
    print(f"\n=== Critique Relations ===")
    print(f"Hard cases: {len(critique_relations['hard_cases'])}")
    print(f"Reflection cases: {len(critique_relations['reflection_cases'])}")
    
    if critique_relations['hard_cases']:
        print(f"\nExample hard case:")
        print(json.dumps(critique_relations['hard_cases'][0], ensure_ascii=False, indent=2))
    
    if critique_relations['reflection_cases']:
        print(f"\nExample reflection case:")
        print(json.dumps(critique_relations['reflection_cases'][0], ensure_ascii=False, indent=2))
    
    # Uncomment below to run the full pipeline (requires LLM API)
    existing_experiences = {}  # Start with empty experience pool
    save_dir = "/home/dell/huangrizhuo/HyperKGC/train_re/results/multi_rollout_test/eval/experience_output"
    new_experiences = updater.run(rollouts, existing_experiences, save_dir)
    print(f"\n=== Final Experiences ===")
    for exp_id, exp in new_experiences.items():
        print(f"[{exp_id}] {exp}")
