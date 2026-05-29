LEGACY_KEY_REPLACEMENTS = (
    ("att_module_h.", "drp_under."),
    ("att_module_l.", "drp_over."),
    ("spatialdeformAttentionModule.", "drr."),
    ("bridge_module_x1.", "cesc_under."),
    ("bridge_module_x3.", "cesc_over."),
    ("layers.", "gca_layers."),
    ("channel_layers_lm.", "cgsf_under_layers."),
    ("channel_layers_rm.", "cgsf_over_layers."),
    ("mlps.", "darb_mix_mlps."),
    ("pim.", "psi."),
    ("iam.", "cross_fusion."),
)


def remap_legacy_state_dict(state_dict):
    """Map earlier experimental module names to the GuideHDR-T public names."""
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in LEGACY_KEY_REPLACEMENTS:
            new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


def align_data_parallel_prefix(state_dict, model):
    target_keys = list(model.state_dict().keys())
    if not target_keys or not state_dict:
        return state_dict

    target_uses_module = target_keys[0].startswith("module.")
    source_keys = list(state_dict.keys())
    source_uses_module = source_keys[0].startswith("module.")

    if target_uses_module and not source_uses_module:
        return {f"module.{key}": value for key, value in state_dict.items()}
    if source_uses_module and not target_uses_module:
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


def load_state_dict_compatible(model, checkpoint, strict=False):
    """Load a checkpoint saved before or after the GuideHDR-T naming cleanup."""
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = remap_legacy_state_dict(state_dict)
    state_dict = align_data_parallel_prefix(state_dict, model)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    return missing, unexpected
