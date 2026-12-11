"""GSM8K prompts and the data split used in every run of the project (v1, v2 and v3 notebooks)."""
import numpy as np

PROMPT_TEMPLATE = ("Solve the following math problem step by step. "
                   "Write the final numeric answer on the last line in the form '#### <number>'.\n\n{question}")


def build_prompt_ids(tok, question):
    """Chat-formatted prompt with Qwen3.5's thinking mode turned off (when the template supports the flag)."""
    msgs = [{"role": "user", "content": PROMPT_TEMPLATE.format(question=question)}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def load_gsm8k_items(tok, split):
    """GSM8K split as a list of dicts with the question, the reference answer and the prompt token ids."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [dict(question=q, answer=a.split("####")[-1].strip().replace(",", ""), input_ids=build_prompt_ids(tok, q))
            for q, a in zip(ds["question"], ds["answer"])]


def split_train_val(train_all, val_size=200, seed=0):
    """Holds out val_size training questions for validation. seed=0 gives the split used in v1, v2 and v3."""
    perm = np.random.default_rng(seed).permutation(len(train_all))
    val = [train_all[k] for k in perm[:val_size]]
    train = [train_all[k] for k in perm[val_size:]]
    return train, val
