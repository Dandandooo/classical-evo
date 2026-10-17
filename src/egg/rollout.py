import torch


class Generator:
    """Greedy-decodes pre-tokenized prompts. Padding is the only collation left, since its length depends on the batch."""

    def __init__(self, model, tokenizer, max_new_tokens):
        self.model, self.tokenizer, self.max_new_tokens = model, tokenizer, max_new_tokens

    @torch.no_grad()
    def __call__(self, input_ids):
        enc = self.tokenizer.pad({"input_ids": input_ids}, padding_side="left", return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
