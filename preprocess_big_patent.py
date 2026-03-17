"""
Preprocess Big Patent dataset for DP-OPD experiments.

Based on the DP-Distill paper (Flemings et al.):
- Uses abstracts as text data
- Uses CPC (Cooperative Patent Classification) code as control codes
- 150K training, 5K validation, 5K testing samples

Usage:
    python preprocess_big_patent.py --output_dir /path/to/data/big_patent
    
    # For smaller test run:
    python preprocess_big_patent.py --output_dir ./data/big_patent --small
"""

import argparse
import csv
import os
from datasets import load_dataset
from tqdm import tqdm


# CPC (Cooperative Patent Classification) codes and their descriptions
CPC_CODES = {
    'a': "Human Necessities",
    'b': "Performing Operations; Transporting",
    'c': "Chemistry; Metallurgy",
    'd': "Textiles; Paper",
    'e': "Fixed Constructions",
    'f': "Mechanical Engineering; Lightning; Heating; Weapons; Blasting",
    'g': "Physics",
    'h': "Electricity",
    'y': "General tagging of new or cross-sectional technology"
}


def format_control_code(cpc_name: str, template: str) -> str:
    """
    Format Big Patent control codes (CPC category names) to provide a richer prompt.
    This keeps the rest of the pipeline unchanged because DP-OPD uses:
        prompt = label + "\\n\\n" + text
    """
    if template == "plain":
        return cpc_name
    if template == "category":
        return f"Category: {cpc_name}"
    if template == "patent":
        # Short but strong anchoring signal; usually fits within prompt_max_length=40-60
        return f"Patent Category: {cpc_name} | Style: Patent abstract | Tone: formal"
    if template == "patent_task":
        # Stronger instruction; consider increasing prompt_max_length
        return (
            f"[PATENT] Category={cpc_name} | "
            f"Task: continue the patent abstract | "
            f"Constraints: technical, formal, invention-focused"
        )
    raise ValueError(f"Unknown cc_template: {template}")

# Dataset sizes per CPC code (from HuggingFace big_patent dataset)
TRAIN_SPLITS = {
    'a': 174134, 'b': 161520, 'c': 101042, 
    'd': 10164, 'e': 34443, 'f': 85568,
    'g': 258935, 'h': 257019, 'y': 124397
}
TOTAL_TRAIN = sum(TRAIN_SPLITS.values())  # 1,207,222

VAL_SPLITS = {
    'a': 9674, 'b': 8973, 'c': 5613, 
    'd': 565, 'e': 1914, 'f': 4754,
    'g': 14385, 'h': 14279, 'y': 6911
}
TOTAL_VAL = sum(VAL_SPLITS.values())  # 67,068

TEST_SPLITS = {
    'a': 9675, 'b': 8974, 'c': 5614, 
    'd': 565, 'e': 1914, 'f': 4754,
    'g': 14386, 'h': 14279, 'y': 6911
}
TOTAL_TEST = sum(TEST_SPLITS.values())  # 67,072


def preprocess_big_patent(
    output_dir: str,
    train_samples: int = 150000,
    val_samples: int = 5000,
    test_samples: int = 5000,
    cache_dir: str = None,
    cc_template: str = "patent",
):
    """
    Download and preprocess Big Patent dataset.
    
    Args:
        output_dir: Directory to save the CSV files
        train_samples: Number of training samples (paper uses 150K)
        val_samples: Number of validation samples (paper uses 5K)
        test_samples: Number of test samples (paper uses 5K)
        cache_dir: HuggingFace cache directory
        cc_template: Control code template format ("plain", "category", "patent", "patent_task")
    """
    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/huggingface")
    
    # Calculate sampling ratios to get proportional samples from each CPC code
    train_ratio = train_samples / TOTAL_TRAIN
    val_ratio = val_samples / TOTAL_VAL
    test_ratio = test_samples / TOTAL_TEST
    
    print(f"Big Patent Dataset Preprocessing")
    print(f"=" * 50)
    print(f"Target samples: {train_samples} train, {val_samples} val, {test_samples} test")
    print(f"Sampling ratios: train={train_ratio:.4f}, val={val_ratio:.4f}, test={test_ratio:.4f}")
    print(f"Output directory: {output_dir}")
    print(f"Cache directory: {cache_dir}")
    print(f"Control code template: {cc_template}")
    print(f"=" * 50)
    
    total_train_ds = []
    total_val_ds = []
    total_test_ds = []
    
    for code, name in tqdm(CPC_CODES.items(), desc="Processing CPC codes"):
        # Calculate samples for this code
        train_count = max(1, round(TRAIN_SPLITS[code] * train_ratio))
        val_count = max(1, round(VAL_SPLITS[code] * val_ratio))
        test_count = max(1, round(TEST_SPLITS[code] * test_ratio))
        
        train_split = f'train[:{train_count}]'
        val_split = f'validation[:{val_count}]'
        test_split = f'test[:{test_count}]'
        
        try:
            train_ds, val_ds, test_ds = load_dataset(
                "big_patent", 
                code,
                split=[train_split, val_split, test_split],
                cache_dir=cache_dir,
            )
            
            # Use abstract as text, format CPC code name as label (control code)
            for sample in train_ds:
                formatted_label = format_control_code(name, cc_template)
                total_train_ds.append([sample['abstract'], formatted_label])
            for sample in val_ds:
                formatted_label = format_control_code(name, cc_template)
                total_val_ds.append([sample['abstract'], formatted_label])
            for sample in test_ds:
                formatted_label = format_control_code(name, cc_template)
                total_test_ds.append([sample['abstract'], formatted_label])
                
        except Exception as e:
            print(f"Warning: Failed to load CPC code '{code}': {e}")
            continue
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Write CSV files
    header = ["text", "label"]
    
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    print(f"\nWriting train dataset ({len(total_train_ds)} samples)...")
    with open(train_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(total_train_ds)
    
    print(f"Writing validation dataset ({len(total_val_ds)} samples)...")
    with open(val_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(total_val_ds)
    
    print(f"Writing test dataset ({len(total_test_ds)} samples)...")
    with open(test_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(total_test_ds)
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Train: {train_path} ({len(total_train_ds)} samples)")
    print(f"   Val:   {val_path} ({len(total_val_ds)} samples)")
    print(f"   Test:  {test_path} ({len(total_test_ds)} samples)")
    
    return train_path, val_path, test_path


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Big Patent dataset for DP-OPD experiments"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/big_patent",
        help="Directory to save processed CSV files",
    )
    parser.add_argument(
        "--train_samples",
        type=int,
        default=200000,
        help="Number of training samples (paper uses 150K)",
    )
    parser.add_argument(
        "--val_samples",
        type=int,
        default=5000,
        help="Number of validation samples (paper uses 5K)",
    )
    parser.add_argument(
        "--test_samples",
        type=int,
        default=5000,
        help="Number of test samples (paper uses 5K)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="HuggingFace cache directory",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use small dataset for testing (15K train, 500 val/test)",
    )
    parser.add_argument(
        "--cc_template",
        type=str,
        default="plain",
        choices=["plain", "category", "patent", "patent_task"],
        help="Control code template format. 'patent' (default) provides rich context similar to Yelp/DBpedia format.",
    )
    
    args = parser.parse_args()
    
    if args.small:
        args.train_samples = 15000
        args.val_samples = 500
        args.test_samples = 500
        print("Using SMALL dataset for testing")
    
    preprocess_big_patent(
        output_dir=args.output_dir,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        test_samples=args.test_samples,
        cache_dir=args.cache_dir,
        cc_template=args.cc_template,
    )


if __name__ == "__main__":
    main()
