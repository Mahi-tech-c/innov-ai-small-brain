# Small Brain, Big Reasoning (Innov-AI-thon 2027)

Team: VOID. Members: Salma, Gaurav, Shilpa (KITSW)

## Approach
LoRA fine-tuning of Qwen3-1.7B (rank 16, alpha 32) on 2,000 of the provided training puzzles and their
step-by-step solutions, using the starter kit's `train_sft.py`. One epoch, 125 optimiser steps.
Inference uses the starter kit's `solve.py`: one greedy generation per puzzle, no tools or parsers.

## Model and data
- Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0)
- Data: `data/train.jsonl` from the starter kit (shuffled with seed 0, first 2,000 rows). No other data.
- Parameters at inference: 1,720,574,976 (limit 2.0B)

## Weights
- https://huggingface.co/salma-tech/innov-ai-weights
- Version: `6ffd25357b80c8c70c2487bab7f6af765dce16bc`
- Layout: `base/` and `adapter/`
- `adapter/adapter_model.safetensors` SHA-256:
  `4c360a5a4ef03bb28e3ba8914e9093262e8dfa188c1e09f57fa0992bd52dce4d`
- All weight hashes: `run_info.json`

## Setup
Requires Python 3.13 and a GPU (tested on a Tesla T4). Commands are for Linux or Colab.

```bash
git clone https://github.com/Mahi-tech-c/innov-ai-small-brain
cd innov-ai-small-brain
pip install torch==2.14.1 transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 huggingface_hub
unzip data/train.zip.zip -d data
```

## Download weights
While the weights repo is private, first set a Hugging Face token with read access:

```bash
export HF_TOKEN=your_token_here
```

Then download:

```bash
hf download salma-tech/innov-ai-weights --revision 6ffd25357b80c8c70c2487bab7f6af765dce16bc --local-dir weights
```

## Reproduce
Trained on Google Colab (1 x Tesla T4), 814 s wall time, 0.23 GPU hours.
It has not been re-run on Kaggle. Library versions are in `logs/train_config.json`.

Unzip the training data to `data/train.jsonl`, then:

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_sft.py \
        --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 2000 --micro-bs 2 --grad-accum 8

## Run inference
Download the weights into `weights/`, then:

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

## Results on `dev.jsonl` (1,000 puzzles, seen families only)

| Family | Untrained | Fine-tuned |
|---|---|---|
| arith | 0.712 | 0.432 |
| blood | 0.208 | 0.424 |
| calendar | 0.408 | 0.304 |
| coding | 0.200 | 0.264 |
| direction | 0.192 | 0.480 |
| scheduling | 0.280 | 0.224 |
| seating | 0.416 | 0.328 |
| series | 0.464 | 0.496 |
| **Overall** | **0.360** | **0.369** |
| Mean generated tokens | 360 | 167 |
| Empty answers | 122 | 26 |

## Limitations
- The overall gain is very small: four families improved and four got worse.
- These puzzles do not measure performance on harder or unseen types.
  The starter kit reports that its own fine-tuned baseline scored below the untrained model on such a test.
