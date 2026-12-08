"""Hugging Face checkpoint discovery and model construction."""

import inspect
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Optional, Union

from .registry import (
    BIOCLIP2_CHECKPOINTS, DINOV3_CHECKPOINTS, GTLOC_CHECKPOINT, PRITHVI2_CHECKPOINTS,
    SAT2SOUND_REPO, SIGLIP2_CHECKPOINTS, _model_class,
)


_COLLECTION = "MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00"


def list_pretrained(query: str = "") -> list[str]:
    """List checkpoint IDs from the Hub collection and supported upstream releases."""
    from huggingface_hub import get_collection

    query = query.lower()
    ids = [item.item_id for item in get_collection(_COLLECTION).items if item.item_type == "model"]
    ids.append(GTLOC_CHECKPOINT)
    ids.extend(PRITHVI2_CHECKPOINTS)
    ids.extend(DINOV3_CHECKPOINTS)
    ids.extend(SIGLIP2_CHECKPOINTS)
    ids.extend(BIOCLIP2_CHECKPOINTS)
    ids.append(SAT2SOUND_REPO)
    return [repo_id for repo_id in dict.fromkeys(ids) if query in repo_id.lower()]


def from_pretrained(architecture: str, checkpoint: Union[str, Path], **kwargs):
    """Load a Hub ID or local checkpoint with the architecture's native loader.

    Keyword arguments such as ``revision`` are passed to the model class.
    RANGE and TaxaBind use configuration-based construction instead.
    """
    model_class = _model_class(architecture)
    loader = getattr(model_class, "from_pretrained", None)
    if loader is None:
        raise NotImplementedError(f"{model_class.__name__} uses from_config() to construct a model.")
    return loader(str(checkpoint), **kwargs)


def _read_config(source, revision):
    if isinstance(source, Mapping):
        return dict(source)

    path = Path(source)
    if path.is_dir():
        path = path / "config.json"
    elif isinstance(source, str) and not path.is_absolute() and not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=source, filename="config.json", revision=revision))

    with path.open(encoding="utf-8") as stream:
        fields = json.load(stream)
    if not isinstance(fields, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return fields


def from_config(
    model_class: Union[type, str],
    repo_id: Union[str, Path, Mapping],
    revision: Optional[str] = None,
    **kwargs,
):
    """Construct a model from architecture settings, with optional field overrides.

    ``model_class`` accepts a model class or a name from ``list_architectures()``.
    ``repo_id`` accepts a Hub repository ID, a directory containing ``config.json``,
    a JSON file, or a mapping of configuration fields. ``revision`` selects the
    Hub branch, tag, or commit. Model-specific constructors may load backbones.
    """
    if isinstance(model_class, str):
        model_class = _model_class(model_class)

    config_class = getattr(model_class, "config_class", None)
    if config_class is not None and "config" not in kwargs:
        from transformers import PreTrainedModel

        if issubclass(model_class, PreTrainedModel):
            # Use the encoder's own config within composite checkpoints such as CLIP.
            if isinstance(repo_id, Mapping):
                fields = repo_id.get(getattr(config_class, "base_config_key", ""), repo_id)
                config = config_class.from_dict({**fields, **kwargs})
            else:
                config = config_class.from_pretrained(repo_id, revision=revision, **kwargs)
            return model_class(config=config)

    fields = {
        key: value for key, value in _read_config(repo_id, revision).items()
        if not key.startswith("_")
    }
    if hasattr(model_class, "_config_constructor_fields"):
        fields = model_class._config_constructor_fields(fields)
    fields.update(kwargs)

    # Preserve keyword-style constructors. Most rshf models instead accept the
    # whole Hub JSON object in a single `config` parameter.
    constructor = inspect.signature(model_class.__init__)
    if "config" in constructor.parameters and "config" not in fields:
        try:
            constructor.bind(None, **fields)
        except TypeError:
            fields = {"config": fields}

    return model_class(**fields)
