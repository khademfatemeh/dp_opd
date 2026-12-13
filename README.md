# DP-OPD: Differentially Private On-Policy Distillation for Language Models

**Fatemeh Khadem, Sajad Mousavi, Yi Fang, and Yuhong Liu**  
**Accepted for publication in *Proceedings on Privacy Enhancing Technologies (PoPETs)*, 2027.**

- **Paper (arXiv):** https://arxiv.org/abs/2604.04461
- **Code:** https://github.com/khademfatemeh/dp_opd

This repository contains the implementation of DP-OPD. The paper's experiments used **PrivateGKDTrainer** (`dp_opd_gkd_trainer.py`) with a frozen GPT-2 Large teacher and a DistilGPT-2 student. At privacy budget ε = 2, the reported perplexities are **41.68 on Yelp** and **30.63 on BigPatent**. The best reported GKD setting is **β = 0 (forward KL)** with fully on-policy training (**λ = 1**).

## Method

DP-OPD trains a student LM with DP-SGD while distilling from a frozen public teacher on student-generated rollouts:

1. Sample private prompts (with optional control codes)
2. Generate on-policy continuations from student
3. Teacher provides token distributions on student trajectories
4. Compute distillation loss on continuation tokens only
5. Update student with DP-SGD (clipping + noise) and log privacy

### Contrasting DP distillation paradigms

| Off-policy | On-policy (DP-OPD) |
|:----------:|:------------------:|
| ![DP off-policy KD](figures/DP_off_Policy_KD_revised.jpg) | ![DP on-policy KD](figures/DP_on_Policy_KD_revised.jpg) |
| *Teacher on fixed/dataset trajectories.* | *Teacher on student-generated trajectories.* |

In DP-OPD, we evaluate teacher targets on **student-generated** trajectories, and enforce privacy solely through DP-SGD on student updates.

## Installation

```bash
cd dp_opd

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install trl  # Only for PrivateGKDTrainer
pip install -e ./dp-transformers
```

## Datasets

Two datasets are supported: **Yelp** (manual download) and **Big Patent** (auto-download).

### Yelp

Download the Yelp Open Dataset from **[https://www.yelp.com/dataset](https://www.yelp.com/dataset)** (sign-in required). Choose **Download JSON** (compressed TAR, ~4.35 GB; uncompressed JSON ~8.65 GB). Extract the archive and pass the directory containing the JSON files (e.g. `review.json`, `business.json`) to the Yelp preprocessor as `--input_dir`.

### Big Patent

No manual download is required. **Big Patent** is automatically downloaded from [Hugging Face](https://huggingface.co/datasets/big_patent) the first time you run `preprocess_big_patent.py`. The script will fetch the dataset and write train/val/test CSV files to `--output_dir`.

## Structure

```
dp_opd/
  dp_opd_trainer.py         # PrivateOPDTrainer (simple, same tokenizer)
  dp_opd_gkd_trainer.py     # PrivateGKDTrainer (TRL GKD, same tokenizer)
  dp_opd_gold_trainer.py    # PrivateGOLDTrainer (cross-tokenizer ULD)
  train_dp_opd.py           # Train with PrivateOPDTrainer
  train_dp_opd_gkd.py       # Train with PrivateGKDTrainer
  train_dp_opd_gold.py      # Train with PrivateGOLDTrainer
  results_dp_opd.py         # Test set perplexity evaluation
  dp_opd_args.py            # Arguments
  dp_opd_data.py            # Data loading
  preprocess_yelp_dp_opd.py # Yelp preprocessing
  preprocess_big_patent.py  # Big Patent preprocessing (auto-downloads from HF)
  run_dp_opd.sh             # Shell script for OPD
  run_dp_opd_gkd.sh         # Shell script for GKD (e.g. Yelp)
  run_dp_opd_gkd_bigpatent.sh  # Shell script for GKD on Big Patent
  run_dp_opd_gold.sh        # Shell script for GOLD
  figures/                  # Paper figures (DP off-policy vs on-policy KD)
  graphs/                   # Plot scripts (e.g. beta ablation)
  run_results.sh            # Shell script for evaluation
```

## Three Trainers

| | PrivateOPDTrainer | PrivateGKDTrainer | PrivateGOLDTrainer |
|---|---|---|---|
| **File** | `dp_opd_trainer.py` | `dp_opd_gkd_trainer.py` | `dp_opd_gold_trainer.py` |
| **Loss** | Reverse-KL (β=1) | Configurable JSD (β) | ULD (cross-tokenizer) |
| **On-policy prob** | Always (λ=1) | Configurable λ | Configurable λ |
| **Cross-tokenizer** | ❌ No | ❌ No | ✅ Yes |
| **TRL required** | No | Yes | No |
| **Best for** | Simple experiments | Loss ablations | Different model families |

All trainers use `dp_transformers.OpacusDPTrainer` for DP-SGD.

### When to use which trainer?

- **PrivateOPDTrainer**: Same tokenizer (e.g., gpt2-large → distilgpt2), simple setup
- **PrivateGKDTrainer**: Same tokenizer, need β/λ ablations
- **PrivateGOLDTrainer**: Different tokenizers (e.g., Llama → GPT-2, Qwen → GPT-2)

## Preprocessing

After obtaining the data (see [Datasets](#datasets)):

**Yelp** (requires manual download from [yelp.com/dataset](https://www.yelp.com/dataset), then run):

```bash
python preprocess_yelp_dp_opd.py \
  --input_dir /path/to/yelp_dataset \
  --output_dir /path/to/yelp_data
```

**Big Patent** (auto-downloads from Hugging Face when you run):

```bash
python preprocess_big_patent.py \
  --output_dir /path/to/big_patent
```

## Training

The commands below are illustrative configurations (including one-epoch examples), not exact reproductions of the paper's reported runs. For the paper's main DP-OPD results, use `PrivateGKDTrainer` with β=0 and λ=1; check the manuscript and experiment configurations for the full training schedule and privacy accounting.

### PrivateOPDTrainer

This simple-trainer example uses reverse KL (β=1).

```bash
python train_dp_opd.py \
  --data_dir /path/to/yelp_data \
  --dataset_name yelp \
  --student_model_name distilgpt2 \
  --teacher_model_name gpt2-large \
  --use_cc \
  --beta 1.0 \
  --lmbda 1.0 \
  --sequence_len 128 \
  --prompt_max_length 64 \
  --max_new_tokens 64 \
  --per_device_train_batch_size 32 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type constant \
  --num_train_epochs 1 \
  --logging_steps 1 \
  --output_dir ./outputs \
  --target_epsilon 2.0 \
  --per_sample_max_grad_norm 1.0 \
  --seed 42
```

### PrivateGKDTrainer

This example uses the paper's best reported divergence setting (β=0, forward KL), but runs only one epoch for illustration.

```bash
TRL_EXPERIMENTAL_SILENCE=1 python train_dp_opd_gkd.py \
  --data_dir /path/to/yelp_data \
  --dataset_name yelp \
  --student_model_name distilgpt2 \
  --teacher_model_name gpt2-large \
  --use_cc \
  --beta 0.0 \
  --lmbda 1.0 \
  --sequence_len 128 \
  --prompt_max_length 64 \
  --max_new_tokens 64 \
  --per_device_train_batch_size 32 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type constant \
  --num_train_epochs 1 \
  --logging_steps 1 \
  --output_dir ./outputs \
  --target_epsilon 2.0 \
  --per_sample_max_grad_norm 1.0 \
  --seed 42 \
  --save_strategy no
```

### PrivateGOLDTrainer (cross-tokenizer)

```bash
python train_dp_opd_gold.py \
  --data_dir /path/to/yelp_data \
  --dataset_name yelp \
  --student_model_name distilgpt2 \
  --teacher_model_name meta-llama/Llama-3.2-1B \
  --use_cc \
  --beta 0.5 \
  --lmbda 1.0 \
  --sequence_len 128 \
  --prompt_max_length 64 \
  --max_new_tokens 64 \
  --per_device_train_batch_size 16 \
  --gradient_accumulation_steps 32 \
  --learning_rate 1e-4 \
  --num_train_epochs 3 \
  --output_dir ./outputs \
  --target_epsilon 2.0 \
  --per_sample_max_grad_norm 1.0 \
  --seed 42
```

## Shell Scripts

```bash
# Make executable
chmod +x run_dp_opd.sh run_dp_opd_gkd.sh run_dp_opd_gold.sh

# Run PrivateOPDTrainer
./run_dp_opd.sh

# Run PrivateGKDTrainer
./run_dp_opd_gkd.sh

# Run PrivateGOLDTrainer (cross-tokenizer)
./run_dp_opd_gold.sh
```

## Advanced Options

### TensorBoard Logging

Monitor training loss in real-time with TensorBoard:

1. **Enable in shell script** (edit any `run_dp_opd*.sh`):
   ```bash
   USE_TENSORBOARD=True   # Change from False to True
   ```

2. **Run training** (Terminal 1):
   ```bash
   ./run_dp_opd_gkd.sh
   ```

3. **Start TensorBoard** (Terminal 2):
   ```bash
   tensorboard --logdir ./outputs
   ```

4. **Open browser**: http://localhost:6006

Logs are saved to `output_dir/<model_name>/runs/` automatically, so each model appears as a separate run in TensorBoard.

You'll see:
- `train/loss` - Training loss curve
- `eval/loss` - Validation loss  
- `train/learning_rate` - LR schedule
- `train/epsilon` - DP privacy budget consumed

### Best Model Selection

Save the best checkpoint (based on validation loss) instead of the final model:

1. **Enable in shell script**:
   ```bash
   LOAD_BEST=True   # Change from False to True
   ```

This automatically sets `save_strategy=epoch` and loads the best checkpoint at the end of training. Requires more disk space for intermediate checkpoints.

### GPU Training

By default, scripts use CPU (for Mac compatibility). To use CUDA GPU:

1. **Enable in shell script**:
   ```bash
   USE_CPU=False   # Change from True to False
   ```

The training scripts automatically detect CUDA and use GPU when `--use_cpu` is not passed.

## Evaluation

Calculate test set perplexity:

```bash
python results_dp_opd.py \
    --test_data_dir /path/to/yelp \
    --model_dir ./outputs/dp-opd-gkd-distilgpt2-yelp-2.0-beta0.5-lmbda1.0-dp \
    --student_model_name distilgpt2 \
    --teacher_model_name gpt2-large \
    --sequence_len 128 \
    --target_epsilon 2.0 \
    --output_file results.json
```

Or use the shell script:

```bash
chmod +x run_results.sh
./run_results.sh ./outputs/your-model-dir
```

## Notes

- `--use_cc`: Enable control codes (include flag to enable, omit to disable)
- `--target_epsilon 2.0`: Consistent with dp_compress defaults
- `--per_sample_max_grad_norm 1.0`: Per-example gradient clipping
- Teacher is frozen, never consumes privacy budget
- At β=1 and λ=1, both OPD and GKD are configured for fully on-policy reverse-KL supervision; numerical equivalence depends on implementation details and settings.
- GOLD trainer uses ULD loss for cross-tokenizer alignment
- **Paper's best reported perplexity configuration**: `PrivateGKDTrainer` with β=0 (forward KL) and λ=1 (fully on-policy). This is based on the reported perplexity ablation; β=0.5 may be useful for other objectives but was not the best setting in that experiment.
- The one-epoch command examples above are illustrative, not complete reproduction recipes. The paper reports five training epochs on Yelp and forty on BigPatent; consult the manuscript and experiment configurations for the complete settings.

## Troubleshooting

### Checkpoint saving fails with "tensors share memory" error

```
RuntimeError: Some tensors share memory (lm_head.weight, wte.weight)
```

**Cause**: Opacus wraps the model in `GradSampleModule`, and GPT-2 models have tied weights (embedding and LM head share the same tensor). The `safetensors` library rejects this.

**Solution**: Use PyTorch format instead of safetensors (already configured in shell scripts):
```bash
--save_safetensors False
```

This saves checkpoints as `pytorch_model.bin` (like dp_compress) instead of `model.safetensors`.

## Running the scripts

The Yelp launchers `run_dp_opd.sh` and `run_dp_opd_gold.sh`, the BigPatent launcher
`run_dp_opd_gkd_bigpatent.sh`, and `run_results.sh` accept a `DATA_DIR` environment
override. For example:

```bash
DATA_DIR=/path/to/data/big_patent bash run_dp_opd_gkd_bigpatent.sh
DATA_DIR=/path/to/data/yelp bash run_results.sh /path/to/checkpoint
```
## Citation

If you use this work, please cite:

```bibtex
@article{khadem2027dpopd,
  title   = {DP-OPD: Differentially Private On-Policy Distillation for Language Models},
  author  = {Khadem, Fatemeh and Mousavi, Sajad and Fang, Yi and Liu, Yuhong},
  journal = {Proceedings on Privacy Enhancing Technologies},
  year    = {2027},
  note    = {Accepted for publication},
  eprint  = {2604.04461},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2604.04461}
}
```

*The final journal DOI, volume, issue, and page range will be added after publication.*
