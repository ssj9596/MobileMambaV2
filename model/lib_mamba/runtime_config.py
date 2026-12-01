"""Runtime keyword overrides for the released Mamba2 blocks."""

_explicit_ssm_kwargs = {}


def set_mobilemamba_ssm_kwargs(**kwargs) -> None:
    """Set global SSM kwargs override for newly constructed SSM blocks."""
    global _explicit_ssm_kwargs
    _explicit_ssm_kwargs = {
        str(key): value
        for key, value in kwargs.items()
        if value is not None
    }


def get_mobilemamba_ssm_kwargs() -> dict:
    return dict(_explicit_ssm_kwargs)


def merge_mobilemamba_ssm_kwargs(base_kwargs: dict | None = None) -> dict:
    merged = dict(base_kwargs or {})
    merged.update(get_mobilemamba_ssm_kwargs())
    return merged
