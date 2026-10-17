import torch


def linear_layers(model, exclude=("lm_head", "visual")):
    """The Linear layers EGGROLL perturbs: everything except the output head and the vision tower."""
    return [m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(e in n for e in exclude)]
