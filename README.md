<div align="center">
<h2>Hyper-KGGen: A Skill-Driven Knowledge Extractor for High-Quality Knowledge Hypergraph Generation</h2>

<p align="center">
  <b>Rizhuo Huang, Yifan Feng, Rundong Xue, Shihui Ying, Jun-Hai Yong, Chuan Shi, Shaoyi Du, Yue Gao</b>
</p>

<p align="center">
  Accepted by <i><b>KDD 2026</b></i>
</p>

</div>

## Overview

<div align="center">
    <img src="figures/overview.png">
</div>

**Figure 1. The framework of the proposed Hyper-KGGen.**

**_Abstract -_** Knowledge hypergraphs surpass traditional binary knowledge graphs by encapsulating complex n-ary atomic facts, providing a more comprehensive paradigm for semantic representation. However, constructing high-quality hypergraphs remains challenging due to the *scenario gap*: generic extractors struggle to generalize across diverse domains with specific jargon, while existing methods often fail to balance structural skeletons with fine-grained details. To bridge this gap, we propose **Hyper-KGGen**, a skill-driven framework that reformulates extraction as a dynamic skill-evolving process. First, Hyper-KGGen employs a *coarse-to-fine* mechanism to systematically decompose documents, ensuring full-dimensional coverage from binary links to complex hyperedges. Crucially, it incorporates an *adaptive skill acquisition* module that actively distills domain expertise into a Global Skill Library. This is achieved via a stability-based feedback loop, where extraction stability serves as a relative reward signal to induce high-quality skills from unstable traces and missed predictions. Additionally, we present **HyperDocRED**, a rigorously annotated benchmark for document-level knowledge hypergraph extraction. Experiments demonstrate that Hyper-KGGen significantly outperforms strong baselines, validating that evolved skills provide substantially richer guidance than static few-shot examples in multi-scenario settings.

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
bash skill_acquisition/scripts/train.sh
```

The script runs `skill_acquisition/train.py` with the default training configuration. You can edit [skill_acquisition/scripts/train.sh](skill_acquisition/scripts/train.sh) to change options such as experiment name, epochs, batch size, rollout group size, rollout concurrency, or similarity threshold.

`--group_size` controls how many rollouts are generated per sample.

Training outputs are saved under:

```text
skill_acquisition/results/<experiment_name>/
```

Each step contains rollout files, intermediate experience files, and the generated `experiences.json`.

## Evaluation

Before evaluation, edit [skill_acquisition/scripts/evaluate.sh](skill_acquisition/scripts/evaluate.sh) and set `--experience_file` to the absolute path of the experience file you want to use.

Example:

```bash
python main.py \
    --experiment_name "test" \
    --output_dir "./results" \
    --similarity_threshold 0.75 \
    --rollout_concurrency 8 \
    --rollout_temperature 0.0 \
    --experience_file /absolute/path/to/Hyper-KGGen/skill_acquisition/results/skill_acquisition/step_1/experiences.json
```

Then run:

```bash
bash skill_acquisition/scripts/evaluate.sh
```

Evaluation outputs are saved under:

```text
skill_acquisition/results/<experiment_name>/
```

The main files are:

```text
rollouts.jsonl
stats.json
```

## Notes

- By default, semantic verification uses API embeddings with `text-embedding-3-small`.
- If `OPENAI_BASE_URL` is not needed, leave it unset.
- Both training and evaluation scripts change into the `skill_acquisition/` directory before running Python files, so they can be launched directly from the repository root.
