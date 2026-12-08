"""The seven evaluation benchmarks and their prompts.

GSM8K, MATH-500 and BBH are few-shot raw completions, AIME 2025, HumanEval and MBPP are zero-shot
completions, and MT-Bench is a chat of two turns.

Datasets are pinned to a revision. The sampled benchmarks keep the first rows of
`Dataset.shuffle(seed=0)`, which is the subset of the paper.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

INSTRUCTION = "\nPlease reason step by step, and put your final answer in \\boxed{}."
CODE_REQUEST = ("Please provide a self-contained Python script that solves the following problem "
                "in a markdown code block:")
CODE_PREFIX = ("Below is a Python script with a self-contained function that solves the problem "
               "and passes corresponding tests:\n```python\n")
CODE_STOPS = ("<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint(", "\n# Test",
              "\nassert ", "\n```")
CHAT_STOPS = ("<|endoftext|>", "</s>", "<|im_end|>")
BBH_SUBTASKS = (
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa", "dyck_languages",
    "formal_fallacies", "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects", "movie_recommendation",
    "multistep_arithmetic_two", "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects", "web_of_lies",
    "word_sorting",
)


@dataclass(frozen=True)
class Task:
    dataset: str
    revision: str
    split: str = "test"
    config: str | None = None
    samples: int | None = None  # rows kept from the seeded shuffle; None keeps the split in order
    stops: tuple = ()  # stop strings


TASKS = {
    "gsm8k": Task("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", config="main", samples=128,
                  stops=("Q:", "</s>", "<|im_end|>")),
    "math500": Task("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", samples=128,
                    stops=("Problem:",)),
    "aime25": Task("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", stops=("Problem:",)),
    "humaneval": Task("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", stops=CODE_STOPS),
    "mbpp": Task("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", config="sanitized",
                 samples=128, stops=CODE_STOPS),
    "bbh": Task("SaylorTwift/bbh", "b5306be6f827cfafbb545ff5a51f96916029b0fd", samples=128,
                stops=("</s>", "Q", "\n\n")),
    "mtbench": Task("HuggingFaceH4/mt_bench_prompts", "e3a795c5e9a82ee40611c416b8a7786c73198991", split="train",
                    stops=CHAT_STOPS),
}


@lru_cache(maxsize=1)
def _fewshot():
    """Three GSM8K, four Minerva MATH and three BBH demonstrations per subtask, from lm-evaluation-harness."""
    return json.loads(Path(__file__).with_name("fewshot.json").read_text(encoding="utf-8"))


def _rows(name, full):
    from datasets import Dataset, load_dataset

    task = TASKS[name]
    if name == "bbh":
        rows = [dict(row, subtask=subtask) for subtask in BBH_SUBTASKS
                for row in load_dataset(task.dataset, subtask, split=task.split, revision=task.revision)]
    else:
        rows = list(load_dataset(task.dataset, task.config, split=task.split, revision=task.revision))
    if task.samples is None or full:
        return rows
    order = Dataset.from_dict({"index": list(range(len(rows)))}).shuffle(seed=0)["index"]
    return [rows[index] for index in order[:task.samples]]


def _prompt(name, row):
    """The text to complete or, for MT-Bench, the first user message."""
    shots = _fewshot()
    if name == "gsm8k":
        demos = [f"Q: {d['question']}\nA: {d['target']}" for d in shots["gsm8k"]]
        return "\n\n".join([*demos, f"Q: {row['question']}{INSTRUCTION}\nA:"])
    if name in ("math500", "aime25"):
        demos = ([f"Problem:\n{d['problem']}\n\nSolution: {d['solution']}" for d in shots["math500"]]
                 if name == "math500" else [])
        return "\n\n".join([*demos, f"Problem:\n{row['problem']}{INSTRUCTION}\n\nSolution:"])
    if name == "bbh":
        subtask = shots["bbh"][row["subtask"]]
        demos = [f"Q: {d['input']}\nA: Let's think step by step.\n{d['target']}" for d in subtask["samples"]]
        return subtask["description"] + "\n\n".join([*demos, f"Q: {row['input']}\nA: Let's think step by step.\n"])
    if name == "mtbench":
        return row["prompt"][0]
    if name == "humaneval":
        # One upstream problem imports inside the function, before its docstring.
        problem = row["prompt"].replace("\ndef max_fill(grid, capacity):\n    import math\n",
                                        "import math\n\ndef max_fill(grid, capacity):\n").strip()
    else:
        text = row["prompt"].replace("[link text](https:// [link text](https:// [link text](https://)))", "")
        problem = f'"""\n{text}\n{row["test_list"][0]}\n"""'
    return f"{CODE_REQUEST}\n```\n{problem}\n```\n{CODE_PREFIX}"


def load(name, tokenizer, *, full=False, max_samples=None):
    """Tokenized requests of one benchmark: dicts with `ids`, `stops` and, for MT-Bench, both questions."""
    requests = []
    for row in _rows(name, full)[:max_samples]:
        prompt = _prompt(name, row)
        if name == "mtbench":
            # The second turn is asked after the model's own first answer.
            request = dict(ids=encode_chat(tokenizer, [{"role": "user", "content": prompt}]),
                           question=prompt, followup=row["prompt"][1])
        else:
            request = dict(ids=tokenizer.encode(prompt, add_special_tokens=False))
        requests.append(dict(request, stops=TASKS[name].stops))
    return requests


def encode_chat(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
