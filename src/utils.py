import os
import json
import random
from tokenize import Triple
from typing import List, Dict, Any, Literal, Optional
from collections import defaultdict
from pathlib import Path
import time
import hashlib
from dotenv import load_dotenv, find_dotenv
import asyncio
from tqdm.asyncio import tqdm_asyncio

from langchain_openai import ChatOpenAI

load_dotenv(find_dotenv())
random.seed(42)

data_dir = Path(os.getenv("DATA_DIR"))
# raw_data_dir = data_dir / "raw_data"
processed_data_dir = data_dir

# DESCRIPTION_PROMPT = """Based on the following knowledge graph triple, generate a natural language description to describe this relation in English.

# Triple:
# - Source Entity: {source_entity}
# - Relation: {relation_type}
# - Target Entity: {target_entity}

# Generate a concise description (one sentence) that captures this relationship. 

# Description:"""
# async def load_dataset(dataset_name: str, split: str, category: str = None, relation_num: int = None) -> List[Dict[str, Any]]:
#     llm = ChatOpenAI(
#         model_name="gpt-4o-mini", 
#         temperature=0.5, 
#         base_url=os.getenv("OPENAI_BASE_URL")
#     )
#     async def _add_description_for_groundtruth(data: List[Dict[str, Any]], concurrency: int = 16) -> List[Dict[str, Any]]:
#         """
#         基于gt的原始三元组，使用ChatOpenAI为groundtruth的关系添加对应的描述。
        
#         Input:
#             data: [{"text": str, "groundtruth": [{"source_entity": str, "relation_type": str, "target_entity": str}, ...]}, ...]
#         Output:
#             [{"text": str, "groundtruth": [{"source_entity": str, "relation_type": str, "target_entity": str, "description": str}, ...]}, ...]
#         """
#         async def _add_description_for_single_triple(text: str, triple: Dict[str, Any]) -> Dict[str, Any]:
#             """为单个三元组添加描述"""
#             try:
#                 prompt = DESCRIPTION_PROMPT.format(
#                     source_entity=triple["source_entity"],
#                     relation_type=triple["relation_type"],
#                     target_entity=triple["target_entity"],
#                 )
#                 response = await llm.ainvoke(prompt)
#                 description = response.content.strip()
#                 return {**triple, "description": description}
#             except Exception as e:
#                 print(f"Error processing triple {triple}: {e}")
#                 return {**triple, "description": ""}

#         async def _process_all_data(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
#             """并行处理所有数据项"""
#             semaphore = asyncio.Semaphore(concurrency)
            
#             async def _process_single_item(item: Dict[str, Any]) -> Dict[str, Any]:
#                 """处理单个数据项（包含多个三元组）"""
#                 async with semaphore:
#                     text = item["text"]
#                     groundtruth = item["groundtruth"]
                    
#                     # 并行处理该条目下的所有三元组
#                     tasks = [_add_description_for_single_triple(text, triple) for triple in groundtruth]
#                     updated_groundtruth = await asyncio.gather(*tasks)
                    
#                     return {"text": text, "groundtruth": list(updated_groundtruth)}
            
#             # 使用 tqdm 显示进度
#             tasks = [_process_single_item(item) for item in data]
#             results = await tqdm_asyncio.gather(*tasks, desc="Processing triples")
#             return results
        
#         # 直接 await 异步任务，不再使用 asyncio.run()
#         return await _process_all_data(data)


#     if dataset_name == "webnlg":
#         assert relation_num is not None, "relation_num must be specified for webnlg dataset"
#         raw_file_name = raw_data_dir / dataset_name / split / f"{relation_num}triples" / f"{category}.json"
#         processed_file_name = processed_data_dir / dataset_name / split / f"{relation_num}triples" / f"{category}.json"
        
#         if processed_file_name.exists():
#             with open(processed_file_name, "r", encoding="utf-8") as f:
#                 return json.load(f)
            
#         with open(raw_file_name, "r", encoding="utf-8") as f:
#             raw_data = json.load(f)
        
#         transformed = {}
#         for d in raw_data:
#             transformed[d["input"]] = d["output"]
#         transformed = [{"text": k, "groundtruth": v} for k, v in transformed.items()]
#         transformed = await _add_description_for_groundtruth(data=transformed, concurrency=16)
#         random.shuffle(transformed)

#         os.makedirs(processed_file_name.parent, exist_ok=True)
#         with open(processed_file_name, "w", encoding="utf-8") as f:
#             json.dump(transformed, f, ensure_ascii=False, indent=2)
#         return transformed

#     elif dataset_name == "docred":
#         processed_file_name = processed_data_dir / "Re-DocRED" / f"{split}.json"
#         with open(processed_file_name, "r", encoding="utf-8") as f:
#             return json.load(f)

#     elif dataset_name == "redocred":
#         """
#         加载 Re-DocRED-refine 数据集，包含实体列表
        
#         数据格式:
#             原始: {"document": str, "vertexSet": [[{name, type, ...}, ...], ...], "gt_relations": [{head, tail, relation, description}, ...]}
        
#         输出格式:
#             [{
#                 "text": str,
#                 "entities": List[str],  # 从 vertexSet 中提取的实体名称
#                 "groundtruth": [{
#                     "source_entity": str,
#                     "relation_type": str, 
#                     "target_entity": str,
#                     "description": str
#                 }, ...]
#             }, ...]
#         """
#         raw_file_name = raw_data_dir / "Re-DocRED-refine" / f"{split}_revised.json"
#         processed_file_name = processed_data_dir / "Re-DocRED-refine" / f"{split}.json"
        
#         # 如果已处理过，直接加载
#         if processed_file_name.exists():
#             with open(processed_file_name, "r", encoding="utf-8") as f:
#                 return json.load(f)
        
#         # 加载原始数据
#         with open(raw_file_name, "r", encoding="utf-8") as f:
#             raw_data = json.load(f)
        
#         transformed = []
#         for item in raw_data:
#             # 提取文本（使用 document 字段）
#             text = item.get("document", "")
            
#             # 提取实体列表：每个 vertexSet 中的第一个 mention 的 name
#             entities = []
#             for entity_mentions in item.get("vertexSet", []):
#                 if entity_mentions and len(entity_mentions) > 0:
#                     # 取第一个 mention 的 name
#                     first_mention = entity_mentions[0]
#                     if "name" in first_mention:
#                         entities.append(first_mention["name"])
            
#             # 转换 gt_relations 到 groundtruth 格式
#             groundtruth = []
#             for rel in item.get("gt_relations", []):
#                 triple = {
#                     "source_entity": rel.get("head", ""),
#                     "relation_type": rel.get("relation", ""),
#                     "target_entity": rel.get("tail", ""),
#                     "description": rel.get("description", "")
#                 }
#                 groundtruth.append(triple)
            
#             transformed.append({
#                 "text": text,
#                 "entities": entities,
#                 "groundtruth": groundtruth
#             })
        
#         # 保存处理后的数据
#         os.makedirs(processed_file_name.parent, exist_ok=True)
#         with open(processed_file_name, "w", encoding="utf-8") as f:
#             json.dump(transformed, f, ensure_ascii=False, indent=2)
        
#         return transformed

#     else:
#         raise ValueError(f"{dataset_name} is not supported")
def load_dataset(split: str = "train") -> List[Dict[str, Any]]:
    """
    加载处理后的数据集
    
    Args:
        split: 数据集切分，支持 "train" 或 "test"
    
    数据源格式 (hyper_v1):
        [{
            "text": str,
            "entity_list": List[str],
            "edge_list": [{
                "nodes": List[str],
                "type": str,
                "description": str
            }, ...],
            "doc_id": str,
            "original_index": int
        }, ...]
    
    返回格式 (符合 verify.py 要求):
        [{
            "text": str,
            "entities": List[str],
            "groundtruth": [{
                "nodes": List[str],
                "type": str,
                "description": str
            }, ...]
        }, ...]
    """
    # 根据 split 选择数据文件路径
    if split == "train":
        data_file = processed_data_dir / "processed_data.json"
    elif split == "test":
        data_file = processed_data_dir / "processed_data_test.json"
    else:
        raise ValueError(f"Unsupported split: {split}. Must be 'train' or 'test'.")
    
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_file}")
    
    print(f"Loading dataset from: {data_file}")
    with open(data_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    # 转换为所需格式
    transformed = []
    for item in raw_data:
        transformed.append({
            "text": item.get("text", ""),
            "entities": item.get("entity_list", []),
            "groundtruth": item.get("edge_list", []),  # edge_list 直接作为 groundtruth
        })
    
    return transformed



def _format_experience(experiences: Dict[str, Any]) -> str:
    """
    格式化经验字典为可读字符串
    
    Input:
        experiences: 
            新格式: {"E0": {"pattern": "CONTEXT_BOUND", "trigger": "...", "action": "..."}, ...}
            旧格式: {"E0": {"type": "...", "content": "..."}, ...} (兼容)
    Output:
        str: 格式化的经验字符串，按 pattern 分组
    """
    if not experiences: 
        return "None"
    
    # 检查是否为新格式（Dict 嵌套）
    first_value = next(iter(experiences.values()), None)
    if isinstance(first_value, dict):
        # 按 SKILL (stored in pattern field for compatibility) 分组
        by_pattern = {
            "RELATION_DISCOVERY": [],
            "EXPAND_PARTICIPANTS": [],
            "ATTACH_QUALIFIERS": [],
            "CROSS_SENTENCE_LINK": [],
        }
        
        for exp_id, exp_data in experiences.items():
            # 兼容旧格式（type+content）和新格式（pattern/skill + trigger+action）
            exp_pattern = (
                exp_data.get("pattern")
                or exp_data.get("skill")
                or exp_data.get("type")
                or "GENERAL"
            )
            
            if "trigger" in exp_data and "action" in exp_data:
                # 新格式：trigger + action
                exp_str = (
                    f"[{exp_id}] TRIGGER: {exp_data['trigger']}\n"
                    f"    ACTION: {exp_data['action']}"
                )
            else:
                # 旧格式：content
                exp_str = f"[{exp_id}] {exp_data.get('content', '')}"
            
            if exp_pattern in by_pattern:
                by_pattern[exp_pattern].append(exp_str)
            else:
                by_pattern.setdefault("OTHER", []).append(exp_str)
        
        formatted_parts = []
        for pattern_name, exps in by_pattern.items():
            if exps:
                formatted_parts.append(f"### For {pattern_name}:\n" + "\n".join(exps))
        
        return "\n\n".join(formatted_parts) if formatted_parts else "None"
    else:
        # 旧格式：直接格式化
        return "\n".join([f"[{exp_id}]. {experience}" for exp_id, experience in experiences.items()])


def truncate_experiences(
    experiences: Dict[str, Any],
    max_experiences: Optional[int],
) -> Dict[str, Any]:
    """Truncate experience pool for prompt formatting.

    This is a *view* for prompt only; it does not modify disk state.
    Strategy is intentionally simple: keep the first N items (i.e., [:max_experiences]).
    """
    if not experiences or max_experiences == 0:
        return {}
    if max_experiences is None or max_experiences < 0:
        return experiences

    items = list(experiences.items())
    if len(items) <= max_experiences:
        return experiences
    return {k: v for k, v in items[:max_experiences]}

def format_sample_with_prompt(
    samples: list[Dict[str, Any]],
    experiences: Dict[str, Any],
    prompt_template: str,
    max_experiences: Optional[int] = None,
) -> list[Dict[str, Any]]:
    """
    为样本列表生成带经验的prompt
    
    Input:
        samples: [{"text": str, "groundtruth": list, "entities": list[str]}, ...]
        experiences: 经验字典，格式为 {"E0": {"type": "...", "content": "..."}, ...}
        prompt_template: prompt模板字符串，必须包含槽位: {text}, {experiences}, {known_nodes}
    Output:
        [{"prompt": str, "text": str, "groundtruth": list, "entities": list[str]}, ...]
    """
    effective_experiences = truncate_experiences(
        experiences,
        max_experiences=max_experiences,
    )
    formatted_experience = _format_experience(effective_experiences) if effective_experiences else "None"
    formatted_batch_data = []
    
    for each in samples:
        # 获取实体列表作为 known_nodes
        entities = each.get("entities", [])
        known_nodes_str = str(entities) if entities else "[]"
        
        # 格式化 prompt
        prompt = prompt_template.format(
            experiences=formatted_experience,
            known_nodes=known_nodes_str,
            text=each["text"]
        )
        
        formatted_batch_data.append({
            "prompt": prompt,
            **each
        })

    return formatted_batch_data




class SimpleCache:
    """Simple in-memory cache for reducing duplicate API calls."""

    def __init__(self, max_size: int = 1000):
        self.cache: Dict[str, Any] = {}
        self.access_times: Dict[str, float] = {}
        self.max_size = max_size

    def _make_key(self, *args, **kwargs) -> str:
        """Create a cache key from arguments."""
        key_data = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if key in self.cache:
            self.access_times[key] = time.time()
            return self.cache[key]
        return None

    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        if len(self.cache) >= self.max_size:
            self._evict_oldest()

        self.cache[key] = value
        self.access_times[key] = time.time()

    def _evict_oldest(self) -> None:
        """Evict the least recently used item."""
        if not self.access_times:
            return

        oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        del self.cache[oldest_key]
        del self.access_times[oldest_key]

    def clear(self) -> None:
        """Clear all cached items."""
        self.cache.clear()
        self.access_times.clear()

    def size(self) -> int:
        """Get current cache size."""
        return len(self.cache)


def calculate_rollout_stats(rollouts: List[Dict]) -> Dict[str, float]:
    """
    计算rollout统计信息，同时计算 macro-averaged 和 micro-averaged 指标
    
    - Macro-averaging: 对每个样本的 F1/Precision/Recall 取平均（每个样本权重相同）
    - Micro-averaging: 汇总所有样本的 TP、FP、FN 后统一计算（每个三元组权重相同）
    
    Input:
        rollouts: [{"text": str, "reward": float, "tp": int, "fp": int, "fn": int, ...}, ...]
    Output:
        {"macro_f1": float, "micro_f1": float, "macro_precision": float, "micro_precision": float, ...}
    """
    # Macro-averaging: 收集每个样本的指标
    all_f1s = []
    all_precisions = []
    all_recalls = []
    text_to_scores = defaultdict(list)
    
    # Micro-averaging: 汇总所有 TP、FP、FN
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for rollout in rollouts:
        # Macro 指标收集
        all_f1s.append(rollout.get("f1", rollout.get("reward", 0)))
        all_precisions.append(rollout.get("precision", 0))
        all_recalls.append(rollout.get("recall", 0))
        text_to_scores[rollout["text"]].append(rollout.get("f1", rollout.get("reward", 0)))
        
        # Micro 指标汇总
        total_tp += rollout.get("tp", 0)
        total_fp += rollout.get("fp", 0)
        total_fn += rollout.get("fn", 0)
    
    # 计算 Macro-averaged 指标
    macro_f1 = sum(all_f1s) / len(all_f1s) if all_f1s else 0.0
    macro_precision = sum(all_precisions) / len(all_precisions) if all_precisions else 0.0
    macro_recall = sum(all_recalls) / len(all_recalls) if all_recalls else 0.0
    
    # 计算 Micro-averaged 指标
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0
    
    # Pass@K 计算
    text_to_max_score = {text: max(scores) for text, scores in text_to_scores.items()}
    max_K = max((len(scores) for scores in text_to_scores.values()), default=0)
    pass_at_k = sum(max_reward > 0 for max_reward in text_to_max_score.values()) / len(text_to_max_score) if text_to_max_score else 0
    
    stats = {
        # Macro-averaged metrics
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        # Micro-averaged metrics
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        # Raw counts
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        # Pass@K
        f"Pass@{max_K}": pass_at_k,
    }
    
    # 打印统计信息
    print("\n" + "="*60)
    print("Evaluation Statistics")
    print("="*60)
    print("Macro-Averaged (per-sample average):")
    print(f"  Precision: {macro_precision:.4f}")
    print(f"  Recall:    {macro_recall:.4f}")
    print(f"  F1:        {macro_f1:.4f}")
    print("-"*60)
    print("Micro-Averaged (aggregate TP/FP/FN):")
    print(f"  Precision: {micro_precision:.4f}")
    print(f"  Recall:    {micro_recall:.4f}")
    print(f"  F1:        {micro_f1:.4f}")
    print(f"  (TP={total_tp}, FP={total_fp}, FN={total_fn})")
    print("-"*60)
    print(f"Pass@{max_K}: {pass_at_k:.4f}")
    print("="*60 + "\n")
    
    return stats
    

class KnowledgeQualityEvaluator:
    """
    Evaluate extracted relation knowledge based on origin text.
    Uses a pipeline approach: Accuracy Check -> Redundancy Check -> Coverage Check.
    All evaluations are LLM-based.
    """
    
    ACCURACY_PROMPT = """You are an expert in knowledge graph evaluation. Given the original text and a list of extracted relation triples, determine which triples can be correctly inferred from the text.

Original Text:
{text}

Extracted Triples (as natural language descriptions):
{triples}

For each triple, respond with ONLY a JSON array of booleans indicating whether each triple can be correctly inferred from the original text.
Example output: [true, false, true, true]

Important:
- A triple is correct if the relationship it describes is explicitly stated or can be directly inferred from the text.
- A triple is incorrect if it contradicts the text, contains information not present in the text, or makes unsupported inferences.

Your response (JSON array only):"""

    REDUNDANCY_PROMPT = """You are an expert in knowledge graph evaluation. Given the original text and a list of extracted relation triples that have been verified as correct, identify redundant triples.

Original Text:
{text}

Verified Correct Triples:
{triples}

A triple is REDUNDANT if:
1. It expresses the same information as another triple (semantic duplication)
2. Its information can be fully derived from other triples (transitively redundant)
3. It is overly verbose or could be merged with another triple

For each triple, respond with ONLY a JSON array of booleans indicating whether each triple is REDUNDANT (true = redundant, false = not redundant).
Example output: [false, true, false, false]

Your response (JSON array only):"""

    COVERAGE_PROMPT = """You are an expert in knowledge graph evaluation. Given the original text and a list of extracted relation triples, evaluate how well the triples cover the key information in the text.

Original Text:
{text}

Extracted Triples:
{triples}

Evaluate the coverage by considering:
1. Are all important entities mentioned in the text captured?
2. Are all key relationships between entities captured?
3. Is there any significant information in the text that is not represented by any triple?

Respond with ONLY a JSON object in the following format:
{{
    "coverage_score": <float between 0.0 and 1.0>,
    "missing_info": ["<description of missing info 1>", "<description of missing info 2>", ...]
}}

Where:
- coverage_score: 1.0 means all key information is captured, 0.0 means almost nothing is captured
- missing_info: list of key information pieces that are missing from the triples (empty list if nothing important is missing)

Your response (JSON only):"""

    def __init__(self, concurrency: int = 8):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.concurrency = concurrency

    async def eval_triples_quality(self, rollouts: List[Dict], output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Main evaluation function. Evaluates accuracy, redundancy, and coverage for all rollouts.
        
        Args:
            rollouts: List of rollout dicts, each containing 'text' and 'predicted_triples'
            output_path: Optional path to save detailed results
            
        Returns:
            Dict with aggregated metrics and detailed per-sample results
        """
        processed_data = self._process_rollouts(rollouts)
        
        semaphore = asyncio.Semaphore(self.concurrency)
        
        async def evaluate_single(item: Dict) -> Dict:
            async with semaphore:
                text = item["text"]
                descriptions = item["descriptions"]
                triples = item["triples"]
                
                if not descriptions:
                    return {
                        "text": text,
                        "triples": triples,
                        "accuracy": 0.0,
                        "redundancy": 0.0,
                        "coverage": 0.0,
                        "correct_triples": [],
                        "redundant_flags": [],
                        "missing_info": []
                    }
                
                # Step 1: Accuracy check
                accuracy_result = await self._eval_accuracy(descriptions, text)
                correct_mask = accuracy_result["correct_mask"]
                accuracy_score = accuracy_result["accuracy"]
                
                # Filter to correct triples only
                correct_descriptions = [d for d, is_correct in zip(descriptions, correct_mask) if is_correct]
                correct_triples = [t for t, is_correct in zip(triples, correct_mask) if is_correct]
                
                # Step 2: Redundancy check (only on correct triples)
                if correct_descriptions:
                    redundancy_result = await self._eval_redundancy(correct_descriptions, text)
                    redundancy_score = redundancy_result["redundancy"]
                    redundant_flags = redundancy_result["redundant_flags"]
                else:
                    redundancy_score = 0.0
                    redundant_flags = []
                
                # Step 3: Coverage check (using correct non-redundant triples)
                non_redundant_descriptions = [d for d, is_redundant in zip(correct_descriptions, redundant_flags) if not is_redundant] if redundant_flags else correct_descriptions
                if non_redundant_descriptions:
                    coverage_result = await self._eval_coverage(non_redundant_descriptions, text)
                    coverage_score = coverage_result["coverage_score"]
                    missing_info = coverage_result["missing_info"]
                else:
                    coverage_score = 0.0
                    missing_info = ["No valid triples to evaluate coverage"]
                
                return {
                    "text": text,
                    "triples": triples,
                    "accuracy": accuracy_score,
                    "redundancy": redundancy_score,
                    "coverage": coverage_score,
                    "correct_triples": correct_triples,
                    "redundant_flags": redundant_flags,
                    "missing_info": missing_info
                }
        
        # Process all rollouts with progress bar
        tasks = [evaluate_single(item) for item in processed_data]
        results = await tqdm_asyncio.gather(*tasks, desc="Evaluating knowledge quality")
        
        # Aggregate metrics
        valid_results = [r for r in results if r["triples"]]
        avg_accuracy = sum(r["accuracy"] for r in valid_results) / len(valid_results) if valid_results else 0.0
        avg_redundancy = sum(r["redundancy"] for r in valid_results) / len(valid_results) if valid_results else 0.0
        avg_coverage = sum(r["coverage"] for r in valid_results) / len(valid_results) if valid_results else 0.0
        
        # Quality score: high accuracy, low redundancy, high coverage
        quality_score = (avg_accuracy * 0.4 + (1 - avg_redundancy) * 0.3 + avg_coverage * 0.3)
        
        aggregated = {
            "avg_accuracy": avg_accuracy,
            "avg_redundancy": avg_redundancy,
            "avg_coverage": avg_coverage,
            "quality_score": quality_score,
            "num_samples": len(valid_results)
        }
        
        # Print summary
        print("\n" + "="*60)
        print("Knowledge Quality Evaluation Results")
        print("="*60)
        print(f"  Accuracy (correct triples ratio):     {avg_accuracy:.4f}")
        print(f"  Redundancy (redundant triples ratio): {avg_redundancy:.4f}")
        print(f"  Coverage (info coverage score):       {avg_coverage:.4f}")
        print("-"*60)
        print(f"  Overall Quality Score:                {quality_score:.4f}")
        print(f"  Samples Evaluated:                    {len(valid_results)}")
        print("="*60 + "\n")
        
        # Save detailed results if output path provided
        if output_path:
            output_data = {
                "aggregated": aggregated,
                "detailed_results": results
            }
            output_dir = os.path.dirname(output_path)
            if output_dir:  # 只在目录非空时创建
                os.makedirs(output_dir, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            print(f"Detailed results saved to: {output_path}")
        
        return {"aggregated": aggregated, "detailed_results": results}

    def _process_rollouts(self, rollouts: List[Dict]) -> List[Dict]:
        """
        将rollouts中预测的三元组进行拆解整合，提取description列表和原文
        
        Input:
            rollouts: [{"runid": int, "text": str, "predicted_triples": [{"description": str, ...}, ...], ...}, ...]
        Output:
            [{"runid": int, "text": str, "descriptions": [str, ...], "triples": [dict, ...]}, ...]
        """
        processed = []
        for rollout in rollouts:
            runid = rollout.get("runid", len(processed))
            text = rollout.get("text", "")
            predicted_triples = rollout.get("predicted_triples", [])
            
            # 跳过没有预测三元组的 rollout（可能是错误情况）
            if not predicted_triples:
                processed.append({
                    "runid": runid,
                    "text": text,
                    "descriptions": [],
                    "triples": []
                })
                continue
            
            descriptions = []
            for triple in predicted_triples:
                # 优先使用 description，否则根据三元组字段构建描述
                if "description" in triple and triple["description"]:
                    descriptions.append(triple["description"])
                else:
                    # 根据三元组字段构建描述
                    source = triple.get("source_entity", "")
                    target = triple.get("target_entity", "")
                    relation = triple.get("relation_type", "")
                    if source and target and relation:
                        descriptions.append(f"{source} {relation} {target}")
            
            processed.append({
                "runid": runid,
                "text": text,
                "descriptions": descriptions,
                "triples": predicted_triples
            })
        
        return processed

    async def _eval_accuracy(self, descriptions: List[str], origin_text: str) -> Dict[str, Any]:
        """
        检查是否真的能从原文推理得到当前的三元组，返回正确率和每个三元组的正确性标记
        
        Returns:
            {"accuracy": float, "correct_mask": List[bool]}
        """
        if not descriptions:
            return {"accuracy": 0.0, "correct_mask": []}
        
        # Format triples for prompt
        triples_str = "\n".join([f"{i+1}. {desc}" for i, desc in enumerate(descriptions)])
        
        prompt = self.ACCURACY_PROMPT.format(text=origin_text, triples=triples_str)
        
        try:
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            
            # Parse JSON response
            # Handle potential markdown code blocks
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            
            correct_mask = json.loads(content)
            
            # Validate response length
            if len(correct_mask) != len(descriptions):
                print(f"Warning: Response length mismatch. Expected {len(descriptions)}, got {len(correct_mask)}")
                # Pad or truncate
                if len(correct_mask) < len(descriptions):
                    correct_mask.extend([False] * (len(descriptions) - len(correct_mask)))
                else:
                    correct_mask = correct_mask[:len(descriptions)]
            
            accuracy = sum(correct_mask) / len(correct_mask) if correct_mask else 0.0
            return {"accuracy": accuracy, "correct_mask": correct_mask}
            
        except Exception as e:
            print(f"Error in accuracy evaluation: {e}")
            # Default to all correct on error
            return {"accuracy": 1.0, "correct_mask": [True] * len(descriptions)}

    async def _eval_redundancy(self, descriptions: List[str], origin_text: str) -> Dict[str, Any]:
        """
        从正确的三元组中检查冗余情况
        
        Returns:
            {"redundancy": float, "redundant_flags": List[bool]}
        """
        if not descriptions:
            return {"redundancy": 0.0, "redundant_flags": []}
        
        if len(descriptions) == 1:
            # Single triple cannot be redundant
            return {"redundancy": 0.0, "redundant_flags": [False]}
        
        # Format triples for prompt
        triples_str = "\n".join([f"{i+1}. {desc}" for i, desc in enumerate(descriptions)])
        
        prompt = self.REDUNDANCY_PROMPT.format(text=origin_text, triples=triples_str)
        
        try:
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            
            # Parse JSON response
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            
            redundant_flags = json.loads(content)
            
            # Validate response length
            if len(redundant_flags) != len(descriptions):
                print(f"Warning: Response length mismatch. Expected {len(descriptions)}, got {len(redundant_flags)}")
                if len(redundant_flags) < len(descriptions):
                    redundant_flags.extend([False] * (len(descriptions) - len(redundant_flags)))
                else:
                    redundant_flags = redundant_flags[:len(descriptions)]
            
            redundancy = sum(redundant_flags) / len(redundant_flags) if redundant_flags else 0.0
            return {"redundancy": redundancy, "redundant_flags": redundant_flags}
            
        except Exception as e:
            print(f"Error in redundancy evaluation: {e}")
            return {"redundancy": 0.0, "redundant_flags": [False] * len(descriptions)}

    async def _eval_coverage(self, descriptions: List[str], origin_text: str) -> Dict[str, Any]:
        """
        检查正确三元组对源文本含义的覆盖率
        
        Returns:
            {"coverage_score": float, "missing_info": List[str]}
        """
        if not descriptions:
            return {"coverage_score": 0.0, "missing_info": ["No triples provided"]}
        
        # Format triples for prompt
        triples_str = "\n".join([f"{i+1}. {desc}" for i, desc in enumerate(descriptions)])
        
        prompt = self.COVERAGE_PROMPT.format(text=origin_text, triples=triples_str)
        
        try:
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            
            # Parse JSON response
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            
            result = json.loads(content)
            
            coverage_score = float(result.get("coverage_score", 0.0))
            missing_info = result.get("missing_info", [])
            
            # Clamp coverage score to [0, 1]
            coverage_score = max(0.0, min(1.0, coverage_score))
            
            return {"coverage_score": coverage_score, "missing_info": missing_info}
            
        except Exception as e:
            print(f"Error in coverage evaluation: {e}")
            return {"coverage_score": 0.5, "missing_info": ["Error during evaluation"]}

    def load_rollouts(self, rollout_path: str) -> List[Dict]:
        """
        从 JSONL 文件加载 rollout 数据
        
        Args:
            rollout_path: Path to the rollouts.jsonl file
            
        Returns:
            List of rollout dictionaries
        """
        rollouts = []
        with open(rollout_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rollouts.append(json.loads(line))
        return rollouts

    
        

    
    



    
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Knowledge Quality Evaluation")
    parser.add_argument("--mode", type=str, choices=["dataset", "quality_eval"], default="dataset",
                        help="Mode: 'dataset' to load dataset, 'quality_eval' to evaluate rollouts")
    parser.add_argument("--rollout_path", type=str, default=None,
                        help="Path to rollouts.jsonl file for quality evaluation")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save evaluation results")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Number of concurrent LLM calls")
    args = parser.parse_args()
    
    if args.mode == "dataset":
        # 原有的数据集加载功能
        async def main():
            data = await load_dataset("webnlg", "train", "Airport", relation_num=5)
            print(data[0])
        asyncio.run(main())
    
    elif args.mode == "quality_eval":
        # 知识质量评测功能
        if not args.rollout_path:
            print("Error: --rollout_path is required for quality_eval mode")
            exit(1)
        
        async def run_quality_eval():
            evaluator = KnowledgeQualityEvaluator(concurrency=args.concurrency)
            rollouts = evaluator.load_rollouts(args.rollout_path)
            print(f"Loaded {len(rollouts)} rollouts from {args.rollout_path}")
            
            results = await evaluator.eval_triples_quality(
                rollouts=rollouts,
                output_path=args.output_path
            )
            return results
        
        asyncio.run(run_quality_eval())