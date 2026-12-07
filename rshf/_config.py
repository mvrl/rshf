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
