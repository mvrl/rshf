"""Configuration inputs shared by the Hub model wrappers."""

from typing import Union

from transformers import PretrainedConfig


# The Hub uses constructor annotations when decoding config.json. A bare
# PretrainedConfig annotation can drop model-specific fields during decoding.
ConfigInput = Union[dict, PretrainedConfig]


def as_config(value: ConfigInput) -> PretrainedConfig:
    if isinstance(value, dict):
        return PretrainedConfig.from_dict(value)
    return value


def hub_loader(options=None, *, supported=("revision", "token", "cache_dir", "local_files_only", "force_download")):
    """Bind per-call download options outside the model config saved by the Hub mixin."""
    options = options or {}
    unsupported = options.keys() - set(supported)
    if unsupported:
        raise TypeError(f"Unsupported options for this checkpoint: {', '.join(sorted(unsupported))}")

    def load(factory, name):
        return factory(name, **options)

    return load
