"""
Evaluation script for DP-OPD models.
Calculates test set perplexity for trained models.

Usage:
    python results_dp_opd.py \
        --test_data_dir /path/to/yelp \
        --model_dir ./outputs_compare/dp-opd-gkd-distilgpt2-yelp-2.0-beta0.5-lmbda1.0-dp \
        --student_model_name distilgpt2 \
        --teacher_model_name gpt2-large \
        --sequence_len 128
"""

import argparse
import os

import torch
from tqdm import tqdm
import transformers
import datasets


def load_model_from_checkpoint(model_dir: str, base_model_name: str, device: torch.device):
    """Load a trained model from checkpoint directory."""
    # Try safetensors first, then pytorch_model.bin
    safetensors_path = os.path.join(model_dir, "model.safetensors")
    pytorch_path = os.path.join(model_dir, "pytorch_model.bin")
    
    # Load base model
    model = transformers.AutoModelForCausalLM.from_pretrained(base_model_name)
    
    if os.path.exists(safetensors_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path)
        # Clean up keys if needed (from GradSampleModule wrapping)
        clean_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("_module.module.", "")
            new_key = new_key.replace("_module.", "")
            new_key = new_key.replace("module.", "")
            clean_state_dict[new_key] = value
        model.load_state_dict(clean_state_dict, strict=False)
        print(f"Loaded model from {safetensors_path}")
    elif os.path.exists(pytorch_path):
        state_dict = torch.load(pytorch_path, map_location=device)
        clean_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("_module.module.", "")
            new_key = new_key.replace("_module.", "")
            new_key = new_key.replace("module.", "")
            clean_state_dict[new_key] = value
        model.load_state_dict(clean_state_dict, strict=False)
        print(f"Loaded model from {pytorch_path}")
    else:
        print(f"Warning: No checkpoint found in {model_dir}, using base model")
    
    model = model.to(device)
    model.eval()  # Ensure eval mode for deterministic evaluation
    return model


def calculate_perplexity(model, tokenizer, text: str, device: torch.device, 
                         max_length: int = 128, stride: int = 64) -> float:
    """
    Calculate perplexity using sliding window approach.
    Based on: https://huggingface.co/docs/transformers/en/perplexity
    """
    model.eval()
    encodings = tokenizer(text, return_tensors="pt")
    
    seq_len = encodings.input_ids.size(1)
    nlls = []
    prev_end_loc = 0
    
    for begin_loc in tqdm(range(0, seq_len, stride), desc="Calculating PPL"):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss
        
        nlls.append(neg_log_likelihood)
        
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break
    
    ppl = torch.exp(torch.stack(nlls).mean())
    return ppl.item()


def main(args):
    # Set seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("cpu")  # MPS has issues with some ops
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load tokenizers
    student_tokenizer = transformers.AutoTokenizer.from_pretrained(args.student_model_name)
    teacher_tokenizer = transformers.AutoTokenizer.from_pretrained(args.teacher_model_name)
    
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token
    if teacher_tokenizer.pad_token is None:
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
    
    # Load test data - sort by text to ensure deterministic order
    test_path = os.path.join(args.test_data_dir, "test.csv")
    dataset = datasets.load_dataset('csv', data_files={'test': test_path})
    # Sort by text to ensure consistent order across runs
    sorted_dataset = dataset['test'].sort('text')
    
    # Build test text with or without control codes
    # Must match training format: if trained with --use_cc, evaluate with --use_cc
    label_columns = [col for col in sorted_dataset.column_names if "label" in col]
    if args.use_cc and label_columns:
        texts = []
        for i in range(len(sorted_dataset)):
            control = "\t".join([str(sorted_dataset[i][col]) for col in label_columns])
            texts.append(f"{control}\n\n{sorted_dataset[i]['text']}")
        test_text = "\n\n".join(texts)
        print(f"Loaded {len(sorted_dataset)} test samples with control codes (sorted)")
    else:
        test_text = "\n\n".join(sorted_dataset['text'])
        print(f"Loaded {len(sorted_dataset)} test samples (sorted)")
    
    # Results dictionary
    results = {}
    
    if not args.skip_baselines:
        # 1. Pre-trained student baseline
        print("\n--- Evaluating pre-trained student (distilgpt2) ---")
        student_pretrained = transformers.AutoModelForCausalLM.from_pretrained(
            args.student_model_name
        ).to(device)
        ppl_student_pretrained = calculate_perplexity(
            student_pretrained, student_tokenizer, test_text, device, 
            args.sequence_len, args.stride
        )
        results['student_pretrained'] = ppl_student_pretrained
        del student_pretrained
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # 2. Pre-trained teacher baseline
        print("\n--- Evaluating pre-trained teacher (gpt2-large) ---")
        teacher_pretrained = transformers.AutoModelForCausalLM.from_pretrained(
            args.teacher_model_name
        ).to(device)
        ppl_teacher_pretrained = calculate_perplexity(
            teacher_pretrained, teacher_tokenizer, test_text, device,
            args.sequence_len, args.stride
        )
        results['teacher_pretrained'] = ppl_teacher_pretrained
        del teacher_pretrained
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 3. DP-OPD trained model (if provided)
    if args.model_dir and os.path.exists(args.model_dir):
        print(f"\n--- Evaluating DP-OPD model from {args.model_dir} ---")
        dp_opd_model = load_model_from_checkpoint(
            args.model_dir, args.student_model_name, device
        )
        ppl_dp_opd = calculate_perplexity(
            dp_opd_model, student_tokenizer, test_text, device,
            args.sequence_len, args.stride
        )
        results['dp_opd'] = ppl_dp_opd
        del dp_opd_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS - Test Set Perplexity (lower is better)")
    print("="*60)
    print(f"{'Model':<40} {'PPL':>10}")
    print("-"*60)
    
    for name, ppl in results.items():
        display_name = {
            'student_pretrained': f'Pre-trained Student ({args.student_model_name})',
            'teacher_pretrained': f'Pre-trained Teacher ({args.teacher_model_name})',
            'dp_opd': f'DP-OPD (ε={args.target_epsilon})',
        }.get(name, name)
        print(f"{display_name:<40} {ppl:>10.2f}")
    
    print("="*60)
    
    # Save results to file
    if args.output_file:
        import json
        with open(args.output_file, 'w') as f:
            json.dump({
                'args': vars(args),
                'results': results,
            }, f, indent=2)
        print(f"\nResults saved to {args.output_file}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DP-OPD models")
    parser.add_argument(
        "--test_data_dir",
        type=str,
        required=True,
        help="Directory containing test.csv"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Directory containing trained DP-OPD model checkpoint"
    )
    parser.add_argument(
        "--student_model_name",
        type=str,
        default="distilgpt2",
        help="Student model name in HuggingFace"
    )
    parser.add_argument(
        "--teacher_model_name",
        type=str,
        default="gpt2-large",
        help="Teacher model name in HuggingFace"
    )
    parser.add_argument(
        "--sequence_len",
        type=int,
        default=128,
        help="Max sequence length for PPL calculation"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=64,
        help="Stride for sliding window PPL calculation"
    )
    parser.add_argument(
        "--target_epsilon",
        type=float,
        default=2.0,
        help="Target epsilon for display purposes"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output JSON file for results"
    )
    parser.add_argument(
        "--use_cc",
        action="store_true",
        help="Prepend control codes (labels) to text, matching training format when --use_cc was used"
    )
    parser.add_argument(
        "--skip_baselines",
        action="store_true",
        help="Skip pre-trained student/teacher baselines (faster, only eval DP model)"
    )
    
    args = parser.parse_args()
    main(args)
