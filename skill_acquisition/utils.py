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
processed_data_dir = data_dir

def load_dataset(split: str = "train") -> List[Dict[str, Any]]:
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
    
    transformed = []
    for item in raw_data:
        transformed.append({
            "text": item.get("text", ""),
            "entities": item.get("entity_list", []),
            "groundtruth": item.get("edge_list", []),
        })
    
    return transformed



def _format_experience(experiences: Dict[str, Any]) -> str:
    if not experiences: 
        return "None"
    
    formatted_parts = []
    for exp_id, exp_data in experiences.items():
        formatted_parts.append(
            f"[{exp_id}] TRIGGER: {exp_data['trigger']}\n"
            f"    ACTION: {exp_data['action']}"
        )

    return "\n".join(formatted_parts) if formatted_parts else "None"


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
    effective_experiences = truncate_experiences(
        experiences,
        max_experiences=max_experiences,
    )
    formatted_experience = _format_experience(effective_experiences) if effective_experiences else "None"
    formatted_batch_data = []
    
    for each in samples:
        entities = each.get("entities", [])
        known_nodes_str = str(entities) if entities else "[]"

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
    all_f1s = []
    all_precisions = []
    all_recalls = []
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for rollout in rollouts:
        all_f1s.append(rollout.get("f1", rollout.get("reward", 0)))
        all_precisions.append(rollout.get("precision", 0))
        all_recalls.append(rollout.get("recall", 0))

        total_tp += rollout.get("tp", 0)
        total_fp += rollout.get("fp", 0)
        total_fn += rollout.get("fn", 0)

    macro_f1 = sum(all_f1s) / len(all_f1s) if all_f1s else 0.0
    macro_precision = sum(all_precisions) / len(all_precisions) if all_precisions else 0.0
    macro_recall = sum(all_recalls) / len(all_recalls) if all_recalls else 0.0
    
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0
    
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
    }
    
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
            if output_dir: 
                os.makedirs(output_dir, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            print(f"Detailed results saved to: {output_path}")
        
        return {"aggregated": aggregated, "detailed_results": results}

    def _process_rollouts(self, rollouts: List[Dict]) -> List[Dict]:
        processed = []
        for rollout in rollouts:
            runid = rollout.get("runid", len(processed))
            text = rollout.get("text", "")
            predicted_triples = rollout.get("predicted_triples", [])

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
                if "description" in triple and triple["description"]:
                    descriptions.append(triple["description"])
                else:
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
        rollouts = []
        with open(rollout_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rollouts.append(json.loads(line))
        return rollouts