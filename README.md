# Hyper-KGGen

Hyper-KGGen is a training-free knowledge hypergraph generation framework. It extracts hyperedges from text, evaluates the extracted graph against annotated data, and iteratively summarizes reusable extraction experiences for later inference.

Repository: [Rizrock/Hyper-KGGen](https://github.com/Rizrock/Hyper-KGGen)

## Installation

This project uses `uv` for environment management.

```bash
git clone https://github.com/Rizrock/Hyper-KGGen.git
cd Hyper-KGGen
uv sync
```

Activate the environment if needed:

```bash
source .venv/bin/activate
```

## Environment Configuration

Create a `.env` file in the repository root:

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
DATA_DIR="/absolute/path/to/Hyper-KGGen/data"
OPENAI_API_KEY="your_api_key"

# Optional: set this only when using an OpenAI-compatible API endpoint.
OPENAI_BASE_URL="https://your-api-endpoint/v1"
```

`DATA_DIR` should point to a directory containing:

```text
processed_data.json
processed_data_test.json
```

The expected data format is:

```json
[
  {
    "text": "...",
    "entity_list": ["entity A", "entity B"],
    "edge_list": [
      {
        "nodes": ["entity A", "entity B"],
        "type": "relation_type",
        "description": "relation description"
      }
    ]
  }
]
```

## Training

Run the training script from the repository root:

```bash
bash src/scripts/train.sh
```

The script runs `src/train.py` with the default training configuration. You can edit [src/scripts/train.sh](src/scripts/train.sh) to change options such as experiment name, epochs, batch size, rollout concurrency, or similarity threshold.

Training outputs are saved under:

```text
src/results/<experiment_name>/
```

Each step contains rollout files, intermediate experience files, and the generated `experiences.json`.

## Evaluation

Before evaluation, edit [src/scripts/evaluate.sh](src/scripts/evaluate.sh) and set `--experience_file` to the absolute path of the experience file you want to use.

Example:

```bash
python main.py \
    --experiment_name "test" \
    --output_dir "./results" \
    --similarity_threshold 0.75 \
    --rollout_concurrency 8 \
    --rollout_temperature 0.0 \
    --experience_file /absolute/path/to/Hyper-KGGen/src/results/train/step_1/experiences.json
```

Then run:

```bash
bash src/scripts/evaluate.sh
```

Evaluation outputs are saved under:

```text
src/results/<experiment_name>/
```

The main files are:

```text
rollouts.jsonl
stats.json
```

## Notes

- By default, semantic verification uses API embeddings with `text-embedding-3-small`.
- If `OPENAI_BASE_URL` is not needed, leave it unset.
- Both training and evaluation scripts change into the `src/` directory before running Python files, so they can be launched directly from the repository root.
