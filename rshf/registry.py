"""Architecture names and their public model entry points."""

from importlib import import_module


GTLOC_CHECKPOINT = "dshatwell23/gtloc"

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


def _model_class(name: str) -> type:
    try:
        target = _ARCHITECTURES[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown architecture {name!r}. Choose from {', '.join(list_architectures())}."
        ) from None
    module, class_name = target.split(".")
    return getattr(import_module(f".{module}", __package__), class_name)
