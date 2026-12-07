# The Sat2Cap checkpoint is a CLIPVisionModelWithProjection. Loading it with the projection
# keeps the output (`image_embeds`) in CLIP's embedding space.
from transformers import CLIPVisionModelWithProjection as Sat2Cap