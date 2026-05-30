import json
import copy
import os
import re
from typing import Any, Dict, List, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from pathlib import Path
import numpy as np
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from prompts import (
    HARD_CASE_CRITIQUE_TEMPLATE,
    REFLECTION_CASE_CRITIQUE_TEMPLATE,
    BATCH_EXPERIENCE_UPDATE_TEMPLATE,
    PRUNE_SKILL_TEMPLATE,
)

class ExperienceUpdater:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-5-mini", 
            temperature=0.5, 
            base_url=os.getenv("OPENAI_BASE_URL")
        )

        # Dedicated LLM for pruning the whole pool
        self.prune_llm = ChatOpenAI(
            model="gpt-5-mini",
            temperature=0.5,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )

    def run(
        self, 
        rollouts: List[Dict], 
        experiences: Dict[str, Dict], 
        save_dir: str, 
        cur_step: int,
        prune_step: int,
        max_workers: int = 16,
        max_operations: int = 1
    ) -> Dict[str, Dict]:
        """
        Main pipeline for experience learning from rollouts.
        
        Args:
            rollouts: List of rollout data from relation extraction
            experiences: Existing experience pool {id: {"type": ..., "content": ...}}
            save_dir: Directory to save intermediate results
            cur_step: Current training step (0-based)
            prune_step: Prune interval in steps. If <= 0, pruning is disabled.
            max_workers: Number of parallel workers
            
        Returns:
            Updated experience pool {id: {"type": ..., "content": ...}}
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Find critique relations (hard cases + reflection cases)
        critique_relations = self._find_critique_relations(rollouts)
        print(f"Found {len(critique_relations['hard_cases'])} hard cases")
        print(f"Found {len(critique_relations['reflection_cases'])} reflection cases")
        
        # Save critique relations
        with open(os.path.join(save_dir, "critique_relations.json"), "w", encoding="utf-8") as f:
            json.dump(critique_relations, f, ensure_ascii=False, indent=2)
        
        # 2. Generate experiences from hard cases
        # hard_case_experiences = self._critique_hard_cases(
        #     hard_cases=critique_relations["hard_cases"],
        #     save_dir=save_dir,
        #     max_workers=max_workers
        # )
        hard_case_experiences = []
        
        # 3. Generate experiences from reflection cases
        reflection_experiences = self._critique_reflection_cases(
            reflection_cases=critique_relations["reflection_cases"],
            save_dir=save_dir,
            max_workers=max_workers
        )
        
        # 4. Batch update experiences
        all_new_experiences = hard_case_experiences + reflection_experiences
        new_experiences = self._batch_update(
            experiences=experiences,
            new_experiences=all_new_experiences,
            save_dir=save_dir
        )
        
        # 5. Reassign experience IDs (E0, E1, E2, ...)
        final_experiences = {
            f"E{i}": exp for i, exp in enumerate(new_experiences.values())
        }

        # 6. Optional pruning pass over the whole pool
        if prune_step and prune_step > 0 and (cur_step + 1) % prune_step == 0:
            final_experiences = self._prune(
                experiences=final_experiences,
                save_dir=save_dir,
            )
        
        # Save final experiences
        with open(os.path.join(save_dir, "experiences.json"), "w", encoding="utf-8") as f:
            json.dump(final_experiences, f, ensure_ascii=False, indent=2)
            
        return final_experiences

    def _prune(
        self,
        experiences: Dict[str, Dict],
        save_dir: str,
        max_retries: int = 3,
    ) -> Dict[str, Dict]:
        """Prune the whole experience pool (merge near-duplicates, delete low-quality entries)."""
        print("Pruning experiences with LLM...")
        filename = os.path.join(save_dir, "prune.json")
        if os.path.exists(filename):
            with open(filename, encoding="utf-8") as f:
                results = json.load(f)
                print(f"Prune loaded from {filename}")
                return results.get("final_experiences", {})

        def _format_exp_for_llm(exp_id: str, exp_data: Dict) -> str:
            # New format: {pattern/skill, trigger, action}
            if isinstance(exp_data, dict) and ("trigger" in exp_data and "action" in exp_data):
                skill = exp_data.get("pattern") or exp_data.get("skill") or exp_data.get("type") or "GENERAL"
                return (
                    f"[{exp_id}] ({skill}) TRIGGER: {str(exp_data.get('trigger', '')).strip()}\n"
                    f"    ACTION: {str(exp_data.get('action', '')).strip()}"
                )
            # Legacy format: {type, content}
            if isinstance(exp_data, dict):
                return f"[{exp_id}] ({exp_data.get('type', 'UNKNOWN')}) {exp_data.get('content', '')}"
            return f"[{exp_id}] {str(exp_data)}"

        if experiences:
            formatted_existing = "\n".join(
                [_format_exp_for_llm(exp_id, exp_data) for exp_id, exp_data in experiences.items()]
            )
        else:
            formatted_existing = "None (empty pool)"

        prompt = PRUNE_SKILL_TEMPLATE.format(existing_experiences=formatted_existing)

        response = ""
        operations: List[Dict[str, Any]] = []
        for attempt in range(max_retries):
            try:
                response = self.prune_llm.invoke(prompt).content
                json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
                if json_match:
                    operations = json.loads(json_match.group(1))
                else:
                    operations = json.loads(response)
                break
            except Exception as e:
                print(f"Warning: attempt {attempt + 1} failed to parse prune response: {e}")

        if not operations:
            print("Failed to get valid prune operations from LLM, skipping prune")
            return experiences

        updated_experiences = copy.deepcopy(experiences)
        ids_to_delete = set()
        ids_merged = set()
        stats = {"keep": 0, "merge": 0, "delete": 0}

        for op in operations:
            operation = str(op.get("operation", "")).upper()

            if operation == "KEEP":
                stats["keep"] += 1
                continue

            if operation == "DELETE":
                target_id = op.get("target_id", "")
                if target_id:
                    ids_to_delete.add(target_id)
                    stats["delete"] += 1
                continue

            if operation == "MERGE":
                exp_pattern = op.get("pattern", "GENERAL")
                exp_trigger = op.get("trigger", "")
                exp_action = op.get("action", "")
                merge_with_ids = op.get("merge_with_ids", [])

                if exp_trigger and exp_action:
                    for mid in merge_with_ids:
                        if mid in updated_experiences:
                            ids_merged.add(mid)

                    new_id = f"E{len(updated_experiences)}"
                    updated_experiences[new_id] = {
                        "pattern": exp_pattern,
                        "trigger": exp_trigger,
                        "action": exp_action,
                    }
                    stats["merge"] += 1

        # Delete (explicit + merged)
        all_ids_to_remove = ids_to_delete | ids_merged
        for exp_id in all_ids_to_remove:
            if exp_id in updated_experiences:
                del updated_experiences[exp_id]

        final_experiences = {f"E{i}": exp for i, exp in enumerate(updated_experiences.values())}

        print(
            f"Prune stats: KEEP={stats['keep']}, MERGE={stats['merge']}, DELETE={stats['delete']}"
        )
        print(f"Experience pool: {len(experiences)} -> {len(final_experiences)}")

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "operations": operations,
                    "stats": stats,
                    "response": response,
                    "final_experiences": final_experiences,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        return final_experiences

    def _find_critique_relations(self, rollouts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析 rollout 数据，找出需要反思的用例。
        
        Returns:
            {
                "hard_cases": [...],          # 所有 rollout 都遗漏的 GT
                "reflection_cases": [...],    # 部分遗漏，可对比学习
            }
        """
        
        def _extract_relevant_info(rollout: Dict, gt_idx: int) -> Dict:
            """提取与特定 GT 相关的 reasoning trajectory 和预测三元组"""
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
        
        # 按 text 分组
        text_to_rollouts = defaultdict(list)
        for r in rollouts:
            text_to_rollouts[r["text"]].append(r)
        
        hard_cases = []
        reflection_cases = []
        
        for text, group in text_to_rollouts.items():
            groundtruth = group[0]["groundtruth"]
            
            # 分析 unmatched_info（遗漏的 GT）
            gt_miss_count = defaultdict(int)
            for r in group:
                for u in r["match_details"].get("unmatched_info", []):
                    gt_miss_count[u["idx"]] += 1
            
            for gt_idx, miss_count in gt_miss_count.items():
                gt_item = groundtruth[gt_idx]
                case_info = {"text": text, "gt_idx": gt_idx, "gt": gt_item}
                
                if miss_count == len(group):
                    # 所有 rollout 都遗漏 → hard case
                    hard_cases.append(case_info)
                else:
                    # 部分遗漏 → 反思用例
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

    def _critique_hard_cases(
        self,
        hard_cases: List[Dict],
        save_dir: str,
        max_workers: int = 16
    ) -> List[str]:
        """
        对 hard cases 进行分析，生成抽象经验。
        """
        filename = os.path.join(save_dir, "hard_case_experiences.json")
        if os.path.exists(filename):
            with open(filename, encoding="utf-8") as f:
                results = json.load(f)
                print(f"Hard case experiences loaded from {filename}")
                return results
        
        def process(case: Dict) -> Dict:
            try:
                gt = case["gt"]
                prompt = HARD_CASE_CRITIQUE_TEMPLATE.format(
                    text=case["text"],
                    source_entity=gt.get("source_entity", ""),
                    relation_type=gt.get("relation_type", ""),
                    target_entity=gt.get("target_entity", ""),
                    description=gt.get("description", "")
                )
                response = self.llm.invoke(prompt).content
                
                # 提取 <Insight> 标签中的 TYPE 和 CONTENT
                insight_pattern = re.compile(r"<Insight>\s*(.*?)\s*</Insight>", re.DOTALL | re.IGNORECASE)
                insight_match = insight_pattern.search(response)
                if not insight_match:
                    return None
                
                insight_text = insight_match.group(1).strip()
                
                # 解析 TYPE 和 CONTENT
                type_match = re.search(r"TYPE:\s*(STRUCTURE_CUE|INFERENCE_HINT|ATTENTION_TRIGGER)", insight_text, re.IGNORECASE)
                content_match = re.search(r"CONTENT:\s*(.+)", insight_text, re.DOTALL | re.IGNORECASE)
                
                if type_match and content_match:
                    return {
                        "type": type_match.group(1).upper(),
                        "content": content_match.group(1).strip()
                    }
                return None
            except Exception as e:
                print(f"Warning: failed in hard case critique, {e}")
                return None
        
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process, case): case for case in hard_cases}
            for future in tqdm(as_completed(futures), total=len(hard_cases), desc="Critiquing hard cases"):
                result = future.result()
                if result:
                    results.append(result)
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        return results

    def _critique_reflection_cases(
        self,
        reflection_cases: List[Dict],
        save_dir: str,
        max_workers: int = 16
    ) -> List[str]:
        """
        对 reflection cases 进行分析，总结成功的推理轨迹为抽象经验。
        """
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
                
                # 格式化预测的三元组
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
                
                # 提取 <Insight> 标签中的 SKILL, TRIGGER, ACTION
                insight_pattern = re.compile(r"<Insight>\s*(.*?)\s*</Insight>", re.DOTALL | re.IGNORECASE)
                insight_match = insight_pattern.search(response)
                if not insight_match:
                    return None
                
                insight_text = insight_match.group(1).strip()
                
                # 解析 SKILL, TRIGGER, ACTION
                # NOTE: for compatibility with downstream code, we store SKILL into the "pattern" field.
                skill_match = re.search(
                    r"SKILL:\s*(RELATION_DISCOVERY|EXPAND_PARTICIPANTS|ATTACH_QUALIFIERS|CROSS_SENTENCE_LINK|TYPE_AND_DESCRIPTION|GENERAL)",
                    insight_text,
                    re.IGNORECASE,
                )
                trigger_match = re.search(r"TRIGGER:\s*(.+?)(?=\nACTION:|$)", insight_text, re.DOTALL | re.IGNORECASE)
                action_match = re.search(r"ACTION:\s*(.+)", insight_text, re.DOTALL | re.IGNORECASE)
                
                if skill_match and trigger_match and action_match:
                    return {
                        "pattern": skill_match.group(1).upper(),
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
        """
        批量更新经验池，使用 LLM 进行去重、合并和删除。
        
        操作类型:
        - ADD: 添加新经验
        - MERGE: 合并新经验与现有经验
        - SKIP: 跳过冗余的新经验
        - DELETE: 删除已经过时或冗余的现有经验
        """
        print("Batch updating experiences with LLM deduplication...")
        filename = os.path.join(save_dir, "batch_update.json")
        if os.path.exists(filename):
            with open(filename, encoding="utf-8") as f:
                results = json.load(f)
                print(f"Batch update loaded from {filename}")
                return results.get("final_experiences", {})
        
        # 过滤掉 None 的新经验
        valid_new = [exp for exp in new_experiences if exp is not None]
        
        if not valid_new:
            print("No new experiences to process")
            return experiences
        
        def _format_exp_for_llm(exp_id: str, exp_data: Dict) -> str:
            # New format: {pattern/skill, trigger, action}
            if isinstance(exp_data, dict) and ("trigger" in exp_data and "action" in exp_data):
                skill = exp_data.get("pattern") or exp_data.get("skill") or exp_data.get("type") or "GENERAL"
                return (
                    f"[{exp_id}] ({skill}) TRIGGER: {exp_data.get('trigger', '').strip()}\n"
                    f"    ACTION: {exp_data.get('action', '').strip()}"
                )
            # Legacy format: {type, content}
            if isinstance(exp_data, dict):
                return f"[{exp_id}] ({exp_data.get('type', 'UNKNOWN')}) {exp_data.get('content', '')}"
            return f"[{exp_id}] {str(exp_data)}"

        # 格式化现有经验
        if experiences:
            formatted_existing = "\n".join([
                _format_exp_for_llm(exp_id, exp_data)
                for exp_id, exp_data in experiences.items()
            ])
        else:
            formatted_existing = "None (empty pool)"
        
        # 格式化新经验（带索引）
        def _format_new_for_llm(i: int, exp: Dict) -> str:
            if isinstance(exp, dict) and ("trigger" in exp and "action" in exp):
                skill = exp.get("pattern") or exp.get("skill") or exp.get("type") or "GENERAL"
                return (
                    f"[{i}] ({skill}) TRIGGER: {exp.get('trigger', '').strip()}\n"
                    f"    ACTION: {exp.get('action', '').strip()}"
                )
            if isinstance(exp, dict):
                return f"[{i}] ({exp.get('type', 'UNKNOWN')}) {exp.get('content', '')}"
            return f"[{i}] {str(exp)}"

        formatted_new = "\n".join([
            _format_new_for_llm(i, exp)
            for i, exp in enumerate(valid_new)
        ])
        
        prompt = BATCH_EXPERIENCE_UPDATE_TEMPLATE.format(
            existing_experiences=formatted_existing,
            new_experiences=formatted_new
        )
        
        # 调用 LLM 获取操作计划
        response = ""
        operations = []
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(prompt).content
                # 提取 JSON
                json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
                if json_match:
                    operations = json.loads(json_match.group(1))
                else:
                    # 尝试直接解析
                    operations = json.loads(response)
                break
            except Exception as e:
                print(f"Warning: attempt {attempt + 1} failed to parse batch update response: {e}")
        
        if not operations:
            print("Failed to get valid operations from LLM, adding all new experiences directly")
            # Fallback: 直接添加所有新经验
            updated_experiences = copy.deepcopy(experiences)
            max_id = len(experiences)
            for exp in valid_new:
                updated_experiences[f"E{max_id}"] = exp
                max_id += 1
            return updated_experiences
        
        # 应用操作
        updated_experiences = copy.deepcopy(experiences)
        ids_to_delete = set()
        ids_merged = set()
        
        stats = {"add": 0, "merge": 0, "skip": 0, "delete": 0}
        
        for op in operations:
            operation = op.get("operation", "").upper()
            
            if operation == "ADD":
                exp_pattern = op.get("pattern", "GENERAL")
                exp_trigger = op.get("trigger", "")
                exp_action = op.get("action", "")
                if exp_trigger and exp_action:
                    new_id = f"E{len(updated_experiences)}"
                    updated_experiences[new_id] = {
                        "pattern": exp_pattern,
                        "trigger": exp_trigger,
                        "action": exp_action
                    }
                    stats["add"] += 1
                    
            elif operation == "MERGE":
                exp_pattern = op.get("pattern", "GENERAL")
                exp_trigger = op.get("trigger", "")
                exp_action = op.get("action", "")
                merge_with_ids = op.get("merge_with_ids", [])
                
                if exp_trigger and exp_action:
                    # 删除被合并的旧经验
                    for mid in merge_with_ids:
                        if mid in updated_experiences:
                            ids_merged.add(mid)
                    
                    # 添加合并后的新经验
                    new_id = f"E{len(updated_experiences)}"
                    updated_experiences[new_id] = {
                        "pattern": exp_pattern,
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
        
        # 执行删除（包括 DELETE 和 MERGE 中被合并的）
        all_ids_to_remove = ids_to_delete | ids_merged
        for exp_id in all_ids_to_remove:
            if exp_id in updated_experiences:
                del updated_experiences[exp_id]
        
        # 重新分配 ID (E0, E1, E2, ...)
        final_experiences = {
            f"E{i}": exp for i, exp in enumerate(updated_experiences.values())
        }
        
        print(f"Batch update stats: ADD={stats['add']}, MERGE={stats['merge']}, SKIP={stats['skip']}, DELETE={stats['delete']}")
        print(f"Experience pool: {len(experiences)} -> {len(final_experiences)}")
        
        # 保存结果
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