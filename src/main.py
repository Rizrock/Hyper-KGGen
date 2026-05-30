import os
import json
import argparse
import asyncio
import copy
import time
import traceback
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from typing import List, Dict, Any, Callable, Tuple
from dataclasses import dataclass, asdict
from tqdm import tqdm
from collections import defaultdict
from pydantic import BaseModel

# from langgraph.graph.state import CompiledStateGraph
from langchain_openai import ChatOpenAI

from verify import KnowledgeGraphEvaluator
from utils import calculate_rollout_stats, KnowledgeQualityEvaluator

load_dotenv(find_dotenv())
data_dir = Path(os.environ["DATA_DIR"])

@dataclass
class RolloutConfig:
    """Rollout配置"""
    rollout_concurrency: int = 16
    task_timeout: float = 3600
    max_retries: int = 3
    max_tokens: int = 16384
    verify_only_semantic: bool = True
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_args(cls, args) -> "RolloutConfig":
        """从argparse参数构建配置"""
        return cls(
            rollout_concurrency=args.rollout_concurrency,
            task_timeout=args.rollout_task_timeout,
            max_retries=getattr(args, 'max_retries', 3),
            max_tokens=args.rollout_max_tokens,
            verify_only_semantic=args.verify_only_semantic,
        )

@dataclass
class RolloutResult:
    """Rollout结果"""
    rollouts: list[dict]
    stats: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)

def load_rollouts(rollout_filename: str) -> List[Dict]:
    """Load existing rollouts from file."""
    results = []
    if os.path.exists(rollout_filename):
        with open(rollout_filename, encoding="utf-8") as f:
            for line in f:
                results.append(json.loads(line))
    return results

def save_rollouts(results: List[Dict], rollout_filename: str):
    """Save rollouts to file."""
    with open(rollout_filename, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

async def rollout_dataset(
    agent: ChatOpenAI,
    data: List[Dict],
    verify_func: Callable,
    config: RolloutConfig,
    rollout_filename: str,
    # use_agent: bool = False,
) -> RolloutResult:
    config = config or RolloutConfig()
    existing_rollouts = load_rollouts(rollout_filename)

    # examine data and existing rollouts
    if len(existing_rollouts) > 0:
        for each in existing_rollouts:
            assert "runid" in each
        data_texts = [each["text"] for each in data]
        rollouts_texts = [each["text"] for each in existing_rollouts]
        assert data_texts == rollouts_texts, (
            f"The texts in data should be the same as existing rollouts {rollout_filename}"
        )
        rollouts = existing_rollouts
    else:
        for sample in data:
            # 初始数据检查
            assert "text" in sample and "groundtruth" in sample
        rollouts = [{"runid": i, **sample} for i, sample in enumerate(data)]
    save_rollouts(rollouts, rollout_filename)

    # create task queue
    task_queue = asyncio.Queue()
    pending_tasks_count = 0
    # 为每个未处理的样本加入队列
    for sample in rollouts:
        if "reasoning_trajectory" not in sample or len(sample["reasoning_trajectory"]) == 0:
            sample_with_retry = copy.deepcopy(sample)
            sample_with_retry["retry_count"] = 0
            await task_queue.put(sample_with_retry)
            pending_tasks_count += 1
    pbar = tqdm(total=pending_tasks_count, desc="Rolling out")

    async def worker(name: str):
        while not task_queue.empty():
            sample = await task_queue.get()
            task_start_time = time.time()
            try:
                # # 根据模式选择输入: agent用text, ChatOpenAI用prompt
                # if use_agent:
                #     input_data = sample["text"]
                # else:
                #     input_data = sample.get("prompt", sample["text"])
                input_data = sample["prompt"]
                
                # 调用 agent 获取结构化输出 (RelationshipKnowledgeList)
                res = await asyncio.wait_for(
                    agent.ainvoke(input_data),
                    timeout=config.task_timeout
                )
                
                task_end_time = time.time()
                
                # 处理多个三元组
                predicted_edges = []
                for edge in res.edges:
                    predicted_edges.append({
                        "nodes": edge.linked_nodes,
                        "type": edge.type,
                        "description": edge.description if hasattr(edge, 'description') else f"{edge.linked_nodes} {edge.type}",
                    })
                
                sample.update(
                    {
                        "reasoning_trajectory": [edge.reasoning_trajectory for edge in res.edges],
                        "predicted_edges": predicted_edges,
                        "error": None,
                        "rollout_time": task_end_time - task_start_time,
                    }
                )
                verify_info =  verify_func(sample, sample["groundtruth"])
                sample["reward"] = verify_info["f1"]
                # sample["precision"] = verify_info["precision"]
                # sample["recall"] = verify_info["recall"]
                # sample["tp"] = verify_info["tp"]
                # sample["fp"] = verify_info["fp"]
                # sample["fn"] = verify_info["fn"]
                
                
                # Task succeeded
                rollouts[sample["runid"]] = sample
                save_rollouts(rollouts, rollout_filename)
                pbar.update(1)

            except Exception as e:
                task_end_time = time.time()
                sample["retry_count"] += 1
                error_info = traceback.format_exc()
                print(f"> error: {error_info}")
                
                if sample["retry_count"] <= config.max_retries:
                    tqdm.write(f"Worker {name}: Task runid={sample['runid']} failed with {type(e).__name__}. Retrying ({sample['retry_count']}/{config.max_retries})...")
                    await task_queue.put(sample) # Re-queue the task
                else:
                    tqdm.write(f"Worker {name}: Task runid={sample['runid']} failed after {config.max_retries} retries. Error: {e}. Traceback: {error_info}")
                    sample.update(
                        {
                            "reasoning_trajectory": [],
                            "predicted_edges": [],
                            "error": error_info,
                            "reward": 0,
                            "precision": 0,
                            "recall": 0,
                            "tp": 0,
                            "fp": 0,
                            "fn": len(sample.get("groundtruth", [])),  # 所有 gold 都是 FN
                            "rollout_time": task_end_time - task_start_time,
                        }
                    )
                    
                    # Task failed permanently
                    rollouts[sample["runid"]] = sample
                    save_rollouts(rollouts, rollout_filename)
                    pbar.update(1)
            finally:
                task_queue.task_done()
    
    workers = [asyncio.create_task(worker(f"worker-{i}")) for i in range(config.rollout_concurrency)]
    await task_queue.join()

    # clean up
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    pbar.close()
    print(f"Successfully processed {len(rollouts)} samples.")
    
    # Calculate stats
    stats = calculate_rollout_stats(rollouts)
    return RolloutResult(rollouts=rollouts, stats=stats)

async def main(args):
    """
    推理主函数，直接使用rollout_dataset获得给定数据集的推理结果。
    使用与 train.py 一致的调用逻辑。
    """
    from utils import load_dataset, format_sample_with_prompt
    from schema import EdgeList
    from prompts import EDGE_EXTRACTION_PROMPT

    # Initialize evaluator
    evaluator = KnowledgeGraphEvaluator(
        similarity_threshold=args.similarity_threshold,
        cache_size=args.cache_size,
        verify_only_semantic=args.verify_only_semantic,
        embedding_type=args.embedding_type,
    )
    rollout_config = RolloutConfig.from_args(args)

    # Create extraction model with EdgeList schema (consistent with train.py)
    extraction_agent = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=args.rollout_temperature,
    ).with_structured_output(EdgeList)

    # Load dataset (consistent with train.py)
    test_data = load_dataset("test")
    print(f"Loaded {len(test_data)} records")
    
    if args.dataset_truncate is not None:
        print(f"- truncated to {args.dataset_truncate}")
        test_data = test_data[:args.dataset_truncate]
    
    # Load experiences if provided
    if args.experience_file and os.path.exists(args.experience_file):
        experiences = json.load(open(args.experience_file))
        print(f"Loaded {len(experiences)} experiences from {args.experience_file}")
    else:
        experiences = {}
        print("No experiences loaded")
    
    # Format data with EDGE_EXTRACTION_PROMPT (consistent with train.py)
    formatted_test_data = format_sample_with_prompt(
        test_data, 
        experiences, 
        EDGE_EXTRACTION_PROMPT,
        max_experiences=args.max_experiences,
    )
    
    # Duplicate for Pass@k evaluation
    if args.pass_k > 1:
        formatted_test_data = formatted_test_data * args.pass_k
        print(f"Duplicated to {len(formatted_test_data)} records for Pass@{args.pass_k} evaluation")

    # Setup output directory
    experiment_dir = Path(args.output_dir) / args.experiment_name
    os.makedirs(experiment_dir, exist_ok=True)
    rollout_filename = experiment_dir / "rollouts.jsonl"
    print(f"Results will be saved to: {rollout_filename}")

    # Rollout the dataset (consistent with train.py calling pattern)
    print("Starting rollouts...")
    rollout_result = await rollout_dataset(
        agent=extraction_agent,
        data=formatted_test_data,
        verify_func=evaluator.verify_func,
        config=rollout_config,
        rollout_filename=str(rollout_filename),
    )
    
    # Save final stats
    stats_filename = experiment_dir / "stats.json"
    json.dump(rollout_result.stats, open(stats_filename, "w"), indent=2)
    print(f"\nFinal stats saved to: {stats_filename}")
    print(f"Rollout stats: {rollout_result.stats}")
    
    # Knowledge Quality Evaluation (optional)
    if args.eval_quality:
        print("\nRunning knowledge quality evaluation...")
        quality_evaluator = KnowledgeQualityEvaluator(concurrency=args.quality_eval_concurrency)
        quality_output_path = str(experiment_dir / "quality_results.json")
        quality_results = await quality_evaluator.eval_triples_quality(
            rollouts=rollout_result.rollouts,
            output_path=quality_output_path
        )
        rollout_result.stats["quality_metrics"] = quality_results["aggregated"]
        # Update stats file with quality metrics
        json.dump(rollout_result.stats, open(stats_filename, "w"), indent=2)
        print(f"Quality evaluation results saved to: {quality_output_path}")
    
    return rollout_result



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knowledge Graph Extraction Inference")
    
    # Experiment settings
    parser.add_argument("--experiment_name", type=str, required=True, help="Name of the experiment")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory for results")
    
    # Dataset settings
    parser.add_argument("--test_data_path", type=str, 
                        default="/home2/huangrizhuo/agent/HyperKGC/data/processed_data/processed_data_test.json",
                        help="Path to the test dataset JSON file")
    parser.add_argument("--dataset_truncate", type=int, default=None, help="Truncate dataset to N samples")
    
    # Experience settings
    parser.add_argument("--experience_file", type=str, default=None, help="Path to experiences JSON file")
    parser.add_argument(
        "--max_experiences",
        type=int,
        default=None,
        help="Truncate loaded experiences to at most N when formatting the extraction prompt (None keeps all)",
    )
    
    # Evaluation settings
    parser.add_argument("--pass_k", type=int, default=1, help="Number of rollouts per sample for Pass@K")
    parser.add_argument("--similarity_threshold", type=float, default=0.75, help="Similarity threshold for verification")
    parser.add_argument("--cache_size", type=int, default=1000, help="Cache size for evaluator")
    
    # Rollout settings
    parser.add_argument("--rollout_concurrency", type=int, default=16, help="Number of concurrent workers")
    parser.add_argument("--rollout_task_timeout", type=float, default=3600, help="Task timeout in seconds")
    parser.add_argument("--rollout_max_tokens", type=int, default=16384, help="Max tokens for LLM")
    parser.add_argument("--rollout_temperature", type=float, default=0.2, help="LLM temperature")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retries for failed tasks")
    parser.add_argument("--verify_only_semantic", type=bool, default=True, help="Only use semantic similarity for verification")
    parser.add_argument("--embedding_type", type=str, default="api", choices=["local", "api"], help="Embedding type: 'local' for SentenceTransformer, 'api' for OpenAI API")
    
    # Agent settings
    # parser.add_argument("--use_agent", action="store_true", help="Use LangGraph two-node agent instead of ChatOpenAI")
    
    # Quality evaluation settings
    parser.add_argument("--eval_quality", action="store_true", help="Run LLM-based knowledge quality evaluation after rollouts")
    parser.add_argument("--quality_eval_concurrency", type=int, default=8, help="Concurrency for quality evaluation LLM calls")
    
    args = parser.parse_args()
    
    # Run main
    asyncio.run(main(args))

