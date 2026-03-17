import argparse
import csv
import json
import os
import random
from collections import Counter


BUSINESS_FILE = "yelp_academic_dataset_business.json"
REVIEW_FILE = "yelp_academic_dataset_review.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess Yelp Open Dataset into train/val/test CSVs."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing Yelp JSON files (business + review).",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write train.csv/val.csv/test.csv.",
    )
    parser.add_argument(
        "--top_k_categories",
        type=int,
        default=10,
        help="Number of most frequent business categories to keep.",
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=1_900_000,
        help="Number of training samples to generate.",
    )
    parser.add_argument(
        "--val_size",
        type=int,
        default=5_000,
        help="Number of validation samples to generate.",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=5_000,
        help="Number of test samples to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    return parser.parse_args()


def iter_json_lines(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_business_categories(business_path: str, top_k: int):
    category_counts = Counter()
    business_categories = {}

    for business in iter_json_lines(business_path):
        categories = business.get("categories")
        if not categories:
            continue
        category_list = [c.strip() for c in categories.split(",") if c.strip()]
        if not category_list:
            continue
        business_id = business.get("business_id")
        if not business_id:
            continue
        business_categories[business_id] = category_list
        category_counts.update(category_list)

    top_categories = {name for name, _ in category_counts.most_common(top_k)}
    business_top_category = {}
    for business_id, categories in business_categories.items():
        match = next((c for c in categories if c in top_categories), None)
        if match:
            business_top_category[business_id] = match

    return top_categories, business_top_category


def is_valid_review(review: dict, business_top_category: dict) -> bool:
    stars = review.get("stars")
    if stars is None:
        return False
    business_id = review.get("business_id")
    if not business_id:
        return False
    return business_id in business_top_category


def format_stars(value) -> str:
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def count_eligible_reviews(review_path: str, business_top_category: dict) -> int:
    count = 0
    for review in iter_json_lines(review_path):
        if is_valid_review(review, business_top_category):
            count += 1
    return count


def main() -> None:
    args = parse_args()
    business_path = os.path.join(args.input_dir, BUSINESS_FILE)
    review_path = os.path.join(args.input_dir, REVIEW_FILE)

    if not os.path.exists(business_path):
        raise FileNotFoundError(f"Missing business file: {business_path}")
    if not os.path.exists(review_path):
        raise FileNotFoundError(f"Missing review file: {review_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading business categories...")
    top_categories, business_top_category = load_business_categories(
        business_path, args.top_k_categories
    )
    print(f"Top categories: {sorted(top_categories)}")
    print(f"Businesses with top categories: {len(business_top_category)}")

    print("Counting eligible reviews...")
    total_eligible = count_eligible_reviews(review_path, business_top_category)
    print(f"Eligible reviews: {total_eligible}")

    total_needed = args.train_size + args.val_size + args.test_size
    if total_eligible < total_needed:
        raise ValueError(
            f"Not enough eligible reviews ({total_eligible}) for requested "
            f"splits ({total_needed})."
        )

    rng = random.Random(args.seed)
    train_remaining = args.train_size
    val_remaining = args.val_size
    test_remaining = args.test_size
    remaining_needed = total_needed
    remaining_eligible = total_eligible

    train_path = os.path.join(args.output_dir, "train.csv")
    val_path = os.path.join(args.output_dir, "val.csv")
    test_path = os.path.join(args.output_dir, "test.csv")

    with open(train_path, "w", encoding="utf-8", newline="") as train_file, \
        open(val_path, "w", encoding="utf-8", newline="") as val_file, \
        open(test_path, "w", encoding="utf-8", newline="") as test_file:
        train_writer = csv.writer(train_file)
        val_writer = csv.writer(val_file)
        test_writer = csv.writer(test_file)

        header = ["text", "label"]
        train_writer.writerow(header)
        val_writer.writerow(header)
        test_writer.writerow(header)

        print("Sampling and writing reviews...")
        for review in iter_json_lines(review_path):
            if not is_valid_review(review, business_top_category):
                continue

            if remaining_needed == 0:
                break

            if rng.random() < (remaining_needed / remaining_eligible):
                business_id = review["business_id"]
                category = business_top_category[business_id]
                stars = format_stars(review.get("stars"))
                label = f"Business Type: {category} | Review Stars: {stars}"
                text = review.get("text", "")

                pick = rng.randint(1, remaining_needed)
                if pick <= train_remaining:
                    train_writer.writerow([text, label])
                    train_remaining -= 1
                elif pick <= train_remaining + val_remaining:
                    val_writer.writerow([text, label])
                    val_remaining -= 1
                else:
                    test_writer.writerow([text, label])
                    test_remaining -= 1
                remaining_needed -= 1

            remaining_eligible -= 1

    print("✅ Yelp preprocessing complete!")
    print(f"Train: {train_path}")
    print(f"Validation: {val_path}")
    print(f"Test: {test_path}")


if __name__ == "__main__":
    main()
