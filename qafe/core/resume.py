"""Pure row-key and missing-condition planning for resumable D1 runs."""


def row_key(item_id: str, condition: str, budget: float, share: float,
            crop_scale: float, R: int) -> tuple:
    """Return the canonical resume key for a condition's dependency level."""
    key_budget: float | None = budget
    key_share: float | None = share
    key_scale: float | None = crop_scale
    if condition == "full":
        key_budget = key_share = key_scale = None
    elif condition in {"lowres", "divprune"}:
        key_share = key_scale = None
    elif condition == "global_only":
        key_scale = None
    return item_id, condition, key_budget, key_share, key_scale, R


def missing_conditions(done: set[tuple], item_id: str, budget: float, share: float,
                       crop_scale: float, R: int, conditions: tuple[str, ...]) -> list[str]:
    """List conditions whose canonical row keys are not complete."""
    return [condition for condition in conditions
            if row_key(item_id, condition, budget, share, crop_scale, R) not in done]


def row_cell(condition: str, budget: float, share: float, crop_scale: float) -> tuple[float | None, float | None, float | None, str]:
    """Return saved cell values and budget role for one condition."""
    if condition == "full":
        return None, None, None, "reference"
    if condition in {"lowres", "divprune"}:
        return budget, None, None, "matched"
    if condition == "global_only":
        return budget, share, None, "partial"
    if condition == "local_only":
        return budget, share, crop_scale, "partial"
    return budget, share, crop_scale, "matched"
