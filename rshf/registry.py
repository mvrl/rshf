"""Architecture names and their public model entry points."""

from importlib import import_module


GTLOC_CHECKPOINT = "dshatwell23/gtloc"
# Official Prithvi-EO-2.0 releases (Apache-2.0), loaded from their own repositories.
PRITHVI2_CHECKPOINTS = tuple(
    f"ibm-nasa-geospatial/Prithvi-EO-2.0-{size}" for size in ("tiny-TL", "100M-TL", "300M", "300M-TL", "600M", "600M-TL")
)

SAT2SOUND_REPO = "MVRL/sat2sound"

# Meta's DINOv3 checkpoints trained on web images. The satellite checkpoints
# (SAT-493M) are in rshf.dinov3_sat.
DINOV3_CHECKPOINTS = (
    "facebook/dinov3-vits16-pretrain-lvd1689m",
    "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "facebook/dinov3-vit7b16-pretrain-lvd1689m",
    "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "facebook/dinov3-convnext-small-pretrain-lvd1689m",
    "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "facebook/dinov3-convnext-large-pretrain-lvd1689m",
)

# Google's PyTorch SigLIP 2 checkpoints. The "naflex" variants take images at
# their native aspect ratio; the others resize to the size in the name.
SIGLIP2_CHECKPOINTS = (
    "google/siglip2-base-patch32-256",
    "google/siglip2-base-patch16-224",
    "google/siglip2-base-patch16-256",
    "google/siglip2-base-patch16-384",
    "google/siglip2-base-patch16-512",
    "google/siglip2-base-patch16-naflex",
    "google/siglip2-large-patch16-256",
    "google/siglip2-large-patch16-384",
    "google/siglip2-large-patch16-512",
    "google/siglip2-so400m-patch14-224",
    "google/siglip2-so400m-patch14-384",
    "google/siglip2-so400m-patch16-256",
    "google/siglip2-so400m-patch16-384",
    "google/siglip2-so400m-patch16-512",
    "google/siglip2-so400m-patch16-naflex",
    "google/siglip2-giant-opt-patch16-256",
    "google/siglip2-giant-opt-patch16-384",
)

# Imageomics' BioCLIP 2 checkpoints on the Hugging Face Hub (MIT).
BIOCLIP2_CHECKPOINTS = (
    "imageomics/bioclip-2",            # ViT-L/14, 768-d embeddings
    "imageomics/bioclip-2.5-vith14",   # ViT-H/14, 1024-d embeddings
)

_ARCHITECTURES = {
    "bioclip": "bioclip.BioCLIP",
    "bioclip2": "bioclip2.BioCLIP2",
    "climplicit": "climplicit.Climplicit",
    "clip": "clip.CLIPModel",
    "clip_text": "clip.CLIPTextModel",
    "clip_vision": "clip.CLIPVisionModel",
    "croma": "croma.CROMA",
    "dinov3": "dinov3.DINOv3",
    "dinov3_sat": "dinov3_sat.Dinov3_Sat",
    "geoclap": "geoclap.GeoCLAP",
    "geoclip": "geoclip.GeoCLIP",
    "gtloc": "gtloc.GTLoc",
    "presto": "presto.Presto",
    "prithvi": "prithvi.Prithvi",
    "prithvi2": "prithvi2.PrithviEO2",
    "prom3e": "prom3e.ProM3E",
    "range": "range.RANGE",
    "rcme": "rcme.RCME",
    "remoteclip": "remoteclip.RemoteCLIP",
    "rvsa": "rvsa.RVSA",
    "sat2cap": "sat2cap.Sat2Cap",
    "sat2sound": "sat2sound.Sat2Sound",
    "satclip": "satclip.SatClip",
    "satmae": "satmae.SatMAE",
    "satmae_fine_ms": "satmae.SatMAE_Fine_MS",
    "satmae_pre_ms": "satmae.SatMAE_Pre_MS",
    "satmaepp": "satmaepp.SatMAEPP",
    "scalemae": "scalemae.ScaleMAE",
    "senclip": "senclip.SenCLIP",
    "siglip2": "siglip2.SigLIP2",
    "sinr": "sinr.SINR",
    "streetclip": "streetclip.StreetCLIP",
    "taxabind": "taxabind.TaxaBind",
    "tte": "tte.TTE",
}


def list_architectures() -> list[str]:
    """List supported architecture names offline, without importing any models."""
    return sorted(_ARCHITECTURES)


def _model_target(name: str) -> str:
    try:
        return _ARCHITECTURES[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown architecture {name!r}. Choose from {', '.join(list_architectures())}."
        ) from None


def _model_class(name: str) -> type:
    module, class_name = _model_target(name).split(".")
    return getattr(import_module(f".{module}", __package__), class_name)
