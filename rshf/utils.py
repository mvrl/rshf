"""Compatibility helpers for existing rshf callers."""

from .hub import from_config, list_pretrained

__all__ = ["from_config", "help", "list_models"]


def list_models(model_name):
    """Print matching pretrained checkpoint IDs."""
    models = list_pretrained(model_name)
    print(f"Available {model_name} pretrained models:\n")
    for repo_id in models:
        print(repo_id)


def help(model):
    """Print a model's docstring."""
    print(model.__doc__)
