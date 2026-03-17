import os
from typing import Dict, List, Tuple

import datasets
import torch
from transformers import PreTrainedTokenizer


def load_prompt_dataset(
    data_dir: str,
    use_cache: bool,
    cache_dir: str,
    max_train_samples: int = None,
    max_eval_samples: int = None,
) -> Tuple[datasets.DatasetDict, List[str]]:
    data_path_train = os.path.join(data_dir, "train.csv")
    data_path_val = os.path.join(data_dir, "val.csv")
    data_path_test = os.path.join(data_dir, "test.csv")
    data_files = {"train": data_path_train, "validation": data_path_val}
    if os.path.exists(data_path_test):
        data_files["test"] = data_path_test

    if use_cache:
        dataset = datasets.load_dataset("csv", data_files=data_files, cache_dir=cache_dir)
    else:
        dataset = datasets.load_dataset("csv", data_files=data_files)

    label_column_names = [name for name in dataset["train"].column_names if "label" in name]
    if "text" not in dataset["train"].column_names:
        raise ValueError("Expected a 'text' column in dataset CSVs.")

    if max_train_samples is not None:
        dataset["train"] = dataset["train"].select(range(min(max_train_samples, len(dataset["train"]))))
    if max_eval_samples is not None:
        dataset["validation"] = dataset["validation"].select(range(min(max_eval_samples, len(dataset["validation"]))))
        if "test" in dataset:
            dataset["test"] = dataset["test"].select(range(min(max_eval_samples, len(dataset["test"]))))

    return dataset, label_column_names


class PromptDataCollator:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        label_column_names: List[str],
        use_cc: bool,
        max_prompt_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.label_column_names = label_column_names
        self.use_cc = use_cc
        self.max_prompt_length = max_prompt_length

    def _build_prompt(self, example: Dict[str, str]) -> str:
        text = str(example.get("text", ""))
        if not self.use_cc:
            return text
        control = "\t".join([str(example.get(name, "")) for name in self.label_column_names])
        return f"{control}\n\n{text}"

    def __call__(self, examples: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        prompts = [self._build_prompt(example) for example in examples]
        tokenized = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_length,
        )
        prompt_lengths = tokenized["attention_mask"].sum(dim=1)
        tokenized["prompt_lengths"] = prompt_lengths
        return tokenized
