"""Load parameter-only inference files against the bundled architectures."""

from pathlib import Path


def parameter_state(model, path: Path):
    import torch
    from safetensors.torch import load_file
    from pixal3d.modules.spatial_control.state_validation import validate_strict_state_dict

    params = dict(model.named_parameters())
    state = load_file(str(path), device="cpu")
    validate_strict_state_dict(state, params, label="inference parameters")
    for name, value in state.items():
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Nonfinite inference parameter {name}")

    # These persistent buffers are deterministic functions of the model config.
    # Fail if a future architecture introduces any other persistent state.
    target = model.state_dict()
    for name in target.keys() - params.keys():
        if name != "rope_phases" and not name.endswith("_contract_digest"):
            raise ValueError(f"Missing persistent state {name}")
        state[name] = target[name].clone()
    return state
