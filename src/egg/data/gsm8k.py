from datasets import load_dataset

INSTRUCTION = "\nReason briefly, then give the final numeric answer after '####'."


def prepare(row, tokenizer):
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["question"] + INSTRUCTION}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {"input_ids": tokenizer(prompt)["input_ids"], "answer": row["answer"].split("####")[-1].strip()}


def load_gsm8k(tokenizer, split):
    """GSM8K with `input_ids` (chat-templated, tokenized prompt) and `answer` (just the final number, as text)."""
    return load_dataset("openai/gsm8k", "main", split=split).map(prepare, fn_kwargs={"tokenizer": tokenizer})
