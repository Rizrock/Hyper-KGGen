import argparse
import asyncio
import copy
import json
import os
import random
from dotenv import load_dotenv, find_dotenv
from pathlib import Path

from langchain_openai import ChatOpenAI

from main import RolloutConfig, rollout_dataset
from experience import ExperienceUpdater
from schema import EdgeList
from utils import load_dataset, format_sample_with_prompt
from prompts import EDGE_EXTRACTION_PROMPT
from verify import KnowledgeGraphEvaluator

random.seed(42)
load_dotenv(find_dotenv())
data_dir = Path(os.environ["DATA_DIR"])

async def main(args):
    rollout_config = RolloutConfig.from_args(args)
    experiment_dir = Path("./results") / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    print(f"Current experiment directory: {experiment_dir}")
    print(f"Rollout config: {rollout_config.to_dict()}")

    extraction_agent = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=args.rollout_temperature,
    ).with_structured_output(EdgeList)

    train_data = load_dataset(
        split="train", 
    )
    
    if args.train_dataset_truncate is not None:
        print(f"- truncated to {args.train_dataset_truncate}")
        train_data = train_data[:args.train_dataset_truncate]

    # Calculate batches
    num_batches = (len(train_data) + args.batchsize - 1) // args.batchsize
    print(f"Total batches: {num_batches} (batch size: {args.batchsize})")

    # Set up stats
    stats_filename = experiment_dir / "stats.json"
    stats = json.load(open(stats_filename)) if stats_filename.exists() else {}

    for epoch in range(args.epochs):
        print("=" * 50)
        print(f"Epoch {epoch}")
        print("=" * 50)

        cur_epoch_dir = experiment_dir / f"epoch_{epoch}"
        os.makedirs(cur_epoch_dir, exist_ok=True)

        # Shuffle data
        shuffled_filename = cur_epoch_dir / "shuffled_data.jsonl"
        if shuffled_filename.exists():
            with open(shuffled_filename) as f:
                shuffled_data = [json.loads(line) for line in f]
            print(f"Loaded {len(shuffled_data)} shuffled records")
        else:
            print("Shuffling data...")
            shuffled_data = copy.deepcopy(train_data)
            random.shuffle(shuffled_data)
            with open(shuffled_filename, "w") as f:
                for each in shuffled_data:
                    f.write(json.dumps(each, ensure_ascii=False) + "\n")

        # Process batches
        for batch_idx in range(num_batches):
            step = epoch * num_batches + batch_idx

            if f"step_{step}" not in stats:
                # Initialize stats for this step
                stats[f"step_{step}"] = {"epoch": epoch, "batch": batch_idx, "complete": False}
            elif stats[f"step_{step}"]["complete"]:
                print(f"\nStep {step} already complete, skipping...")
                continue

            print(f"\n{'='*50}")
            print(f"Step {step} (Epoch {epoch}, Batch {batch_idx})")
            print(f"{'='*50}")
            
            cur_step_dir = experiment_dir / f"step_{step}"
            os.makedirs(cur_step_dir, exist_ok=True)

            batch_start = batch_idx * args.batchsize
            batch_end = min((batch_idx + 1) * args.batchsize, len(shuffled_data))
            batch_data = copy.deepcopy(shuffled_data[batch_start:batch_end])

            rollout_filename = cur_step_dir / "rollouts.jsonl"
            # # 初始化/加载 rollouts
            # rollouts = load_rollouts(rollout_file_name)

            if step > 0:
                prev_experience_filename = experiment_dir / f"step_{step}" / "experiences.json"
                if prev_experience_filename.exists():
                    experiences = json.load(open(prev_experience_filename))
                    print(f"Loaded {len(experiences)} experiences from previous step")
                else:
                    experiences = {}
                    print("No previous experiences found")
            else:
                experiences = {}
                print("First step, no experiences yet")
            
            formatted_batch_data = format_sample_with_prompt(
                    batch_data,
                    experiences,
                    EDGE_EXTRACTION_PROMPT,
                    max_experiences=args.max_experiences,
            )
            # Duplicate for GRPO
            print(f"GRPO rollout number: {args.grpo_n}")
            formatted_batch_data = formatted_batch_data * args.grpo_n

            # Initialize verifier
            evaluator = KnowledgeGraphEvaluator(
                args.similarity_threshold, 
                args.cache_size, 
                args.verify_only_semantic,
                args.embedding_type
            )

            # Rollout
            print("Starting rollouts...")
            rollout_result = await rollout_dataset(
                agent=extraction_agent,
                data=formatted_batch_data,
                config=rollout_config,
                rollout_filename=rollout_filename,
                verify_func=evaluator.verify_func,
                # use_agent=args.use_agent,
            )
            stats[f"step_{step}"]["rollout"] = rollout_result.stats
            rollouts = rollout_result.rollouts

            # Generate experiences
            next_step_dir = experiment_dir / f"step_{step+1}"
            os.makedirs(next_step_dir, exist_ok=True)
            next_experience_filename = next_step_dir / "experiences.json"
            
            if next_experience_filename.exists():
                print(f"Experiences already exist for next step, skipping")
            else:
                print("Generating experiences...")
                
                # Initialize updater
                updater = ExperienceUpdater()
                new_experiences = updater.run(
                    rollouts=rollouts,
                    experiences=experiences,
                    save_dir=cur_step_dir, #NOTE: double check
                    cur_step=step,
                    prune_step=args.prune_step,
                    max_operations=args.max_update_operations,
                    max_workers=args.max_workers
                )
                json.dump(new_experiences, open(next_experience_filename, "w"), indent=2)
                print(f"Saved {len(new_experiences)} experiences to {next_experience_filename}")

            # Save stats
            stats[f"step_{step}"]["complete"] = True
            json.dump(stats, open(stats_filename, "w"), indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training-free KG Extraction")
    
    # Experiment settings
    parser.add_argument("--experiment_name", type=str, required=True, help="Name of the experiment")
    
    # Dataset settings
    # parser.add_argument("--train_dataset", type=str, required=True, help="Training dataset name")
    # parser.add_argument("--val_dataset", type=str, required=True, help="Validation dataset name")
    # parser.add_argument("--category", type=str, default=None, help="Category filter (e.g., Airport) - required for webnlg")
    # parser.add_argument("--relation_num", type=int, default=None, help="Number of relations filter - required for webnlg")
    parser.add_argument("--train_dataset_truncate", type=int, default=None, help="Truncate train dataset to N samples")
    parser.add_argument("--val_dataset_truncate", type=int, default=None, help="Truncate val dataset to N samples")
    
    # Training settings
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batchsize", type=int, default=16, help="Batch size")
    parser.add_argument("--grpo_n", type=int, default=4, help="Number of rollouts per sample for GRPO")

    # evaluation settings
    parser.add_argument("--similarity_threshold", type=float, default=0.8, help="Similarity threshold for verification")
    parser.add_argument("--cache_size", type=int, default=1000, help="Cache size for verification")
    parser.add_argument("--verify_only_semantic", default=True, help="Whether to verify only semantic correctness")
    parser.add_argument("--embedding_type", type=str, default="api", choices=["local", "api"], help="Embedding type: 'local' for SentenceTransformer, 'api' for OpenAI API")
    
    # Rollout settings
    parser.add_argument("--rollout_concurrency", type=int, default=16, help="Number of concurrent workers")
    parser.add_argument("--rollout_task_timeout", type=float, default=3600, help="Task timeout in seconds")
    parser.add_argument("--rollout_max_tokens", type=int, default=16384, help="Max tokens for LLM")
    parser.add_argument("--rollout_temperature", type=float, default=0.3, help="LLM temperature")
    
    # Experience update settings
    parser.add_argument("--max_update_operations", type=int, default=1, help="Max operations for experience update")
    parser.add_argument("--max_workers", type=int, default=16, help="Max workers for experience update")

    # Experience prompt formatting settings
    parser.add_argument(
        "--max_experiences",
        type=int,
        default=None,
        help="Truncate loaded experiences to at most N when formatting the extraction prompt (None keeps all)",
    )

    # Experience prune settings
    parser.add_argument("--prune_step", type=int, default=0, help="Prune experience pool every N steps (0 disables)")
    
    # Agent settings
    # parser.add_argument("--use_agent", action="store_true", help="Use LangGraph two-node agent instead of ChatOpenAI")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    asyncio.run(main(args))
