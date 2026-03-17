from dataclasses import dataclass, field
import os


@dataclass
class ModelArguments:
    data_dir: str = field(
        default="./",
        metadata={"help": "Path to dataset directory with train/val CSVs."},
    )
    dataset_name: str = field(
        default="yelp",
        metadata={"help": "Name of dataset used for naming outputs."},
    )
    student_model_name: str = field(
        default="distilgpt2",
        metadata={"help": "Student model name in HuggingFace."},
    )
    teacher_model_name: str = field(
        default="gpt2-large",
        metadata={"help": "Teacher model name in HuggingFace (e.g., gpt2, gpt2-medium, gpt2-large)."},
    )
    sequence_len: int = field(
        default=128,
        metadata={"help": "Max sequence length for tokenization."},
    )
    prompt_max_length: int = field(
        default=64,
        metadata={"help": "Max prompt length before generation."},
    )
    max_new_tokens: int = field(
        default=64,
        metadata={"help": "Number of tokens to generate for on-policy rollouts."},
    )
    use_cc: bool = field(
        default=False,
        metadata={"help": "Whether to prepend control codes to prompts."},
    )
    use_hf_cache: bool = field(
        default=False,
        metadata={"help": "Whether to use HuggingFace cache directory."},
    )
    cache_dir: str = field(
        default=os.path.expanduser("~/.cache"),
        metadata={"help": "Cache directory for HuggingFace data."},
    )
    do_sample: bool = field(
        default=True,
        metadata={"help": "Use sampling in student rollouts."},
    )
    top_p: float = field(
        default=0.9,
        metadata={"help": "Top-p for sampling in student rollouts."},
    )
    top_k: int = field(
        default=0,
        metadata={"help": "Top-k for sampling in student rollouts (0 disables)."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature for student rollouts."},
    )
    distill_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature used in GOLD/reverse-KL distillation loss."},
    )
    max_train_samples: int = field(
        default=None,
        metadata={"help": "Optional cap on number of train samples."},
    )
    max_eval_samples: int = field(
        default=None,
        metadata={"help": "Optional cap on number of eval samples."},
    )

    # GKD/GOLD specific parameters
    lmbda: float = field(
        default=1.0,
        metadata={"help": "On-policy probability (1.0=always on-policy, 0.0=off-policy)."},
    )
    beta: float = field(
        default=1.0,
        metadata={"help": "JSD interpolation (0=forward-KL, 0.5=JSD, 1=reverse-KL)."},
    )
