from dataclasses import dataclass
from inspect import signature
from typing import Optional, Tuple

import torch
from transformers import CLIPVisionModel, CLIPVisionModelWithProjection
from transformers.utils import ModelOutput


@dataclass
class Sat2CapOutput(ModelOutput):
    """Sat2Cap output.

    ``image_embeds`` is the projected embedding in CLIP's space (what Sat2Cap was trained to
    produce). ``last_hidden_state`` and ``pooler_output`` are the same fields, in the same
    order, that earlier rshf versions returned, so existing code keeps working.
    """
    last_hidden_state: Optional[torch.FloatTensor] = None
    pooler_output: Optional[torch.FloatTensor] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    image_embeds: Optional[torch.FloatTensor] = None


class Sat2Cap(CLIPVisionModelWithProjection):
    """Sat2Cap overhead-image encoder.

    The checkpoint (MVRL/Sat2Cap) includes CLIP's visual projection. Earlier rshf versions
    loaded it as ``CLIPVisionModel``, which dropped the projection. This class keeps it and
    returns both ``image_embeds`` (projected, CLIP space) and the old ``pooler_output``.
    """

    # transformers 5 flattened CLIPVisionModel (no `.vision_model`), so code written against
    # the old Sat2Cap may use these attributes directly. Forward them to the vision tower.
    @property
    def embeddings(self):
        return self.vision_model.embeddings

    @property
    def pre_layrnorm(self):
        return self.vision_model.pre_layrnorm

    @property
    def encoder(self):
        return self.vision_model.encoder

    @property
    def post_layernorm(self):
        return self.vision_model.post_layernorm

    def forward(self, pixel_values=None, return_dict=None, **kwargs):
        # Older Transformers towers take return_dict directly, 4.57 always
        # returns a ModelOutput, and 5.x handles return_dict on CLIPVisionModel.
        if isinstance(self.vision_model, CLIPVisionModel) or "return_dict" in signature(self.vision_model.forward).parameters:
            kwargs["return_dict"] = True
        vision_outputs = self.vision_model(pixel_values=pixel_values, **kwargs)
        if not (self.config.return_dict if return_dict is None else return_dict):
            return vision_outputs.to_tuple()
        return Sat2CapOutput(
            last_hidden_state=vision_outputs.last_hidden_state,
            pooler_output=vision_outputs.pooler_output,
            hidden_states=vision_outputs.hidden_states,
            attentions=vision_outputs.attentions,
            image_embeds=self.visual_projection(vision_outputs.pooler_output),
        )
