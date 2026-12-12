"""Registry: resolve string names from configs to objects."""

from .models.controls import FFMatched, UntiedStack, UntiedStackMatched
from .models.decoupled import TRMDecoupled
from .models.mixer import (
    TRMMixer,
    TRMMixerFused,
    TRMMixerNoMix,
    TRMMixerNoMixDistinctW,
    TRMMixerNoMixUnsharedRO,
    TRMMixerUnsharedRO,
    UntiedMixerStack,
    UntiedMixerStackMatched,
)
from .models.strm import STRMMixer, UntiedSTRMMixerMatched
from .models.trm import TRM

MODEL_REGISTRY = {
    "trm": TRM,
    "trm_decoupled": TRMDecoupled,
    "trm_mixer": TRMMixer,
    "strm_mixer": STRMMixer,
    "untied_strm_matched": UntiedSTRMMixerMatched,
    "trm_mixer_fused": TRMMixerFused,  # trm_mixer with token-mixing dispatched to a CUDA kernel
    "trm_mixer_nomix": TRMMixerNoMix,  # M31: shared-readout, non-mixing control
    # M32 controls: split M31's Δ(nomix−ff) into readout / channel-independence / weight-sharing.
    "trm_mixer_unsharedro": TRMMixerUnsharedRO,  # mix ON, UNSHARED readout (CD readout cross-check)
    "trm_mixer_nomix_unsharedro": TRMMixerNoMixUnsharedRO,  # CI, UNSHARED readout (readout isolate)
    "trm_mixer_nomix_distinctw": TRMMixerNoMixDistinctW,  # CI, per-cell DISTINCT weights
    "untied_mixer": UntiedMixerStack,
    "untied_mixer_matched": UntiedMixerStackMatched,
    "ff_matched": FFMatched,
    "untied_stack": UntiedStack,
    "untied_matched": UntiedStackMatched,
}


def get_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
