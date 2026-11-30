from adaloop.core.cost.flops import flops_multi_image, flops_total, flops_vit
from adaloop.schemas.cost import CostParams


def test_multi_image_cost_sums_each_vision_grid_and_selector():
    params = CostParams(1, 2, 3, 1, 2, 1, 2, 3, 4, 1, 2, (2, 2), (None, None), (1, 1), 2, 4, 2)
    grids = [(1, 2, 3), (1, 1, 2)]
    result = flops_multi_image(params, 20, 3, 1, grids, flops_selector=17)
    assert result["flops_vit"] == sum(flops_vit(params, [grid]) for grid in grids)
    single = flops_total(params, 20, 3, 1, grids)
    assert result["flops_prefill"] == single["flops_prefill"]
    assert result["flops_decode"] == single["flops_decode"]
    assert result["flops_total"] == single["flops_total"] + 17
