from qafe.core.resume import missing_conditions, row_key, row_cell

CONDITIONS = ("full", "lowres", "divprune", "global_only", "local_only", "global_random")


def test_done_cell_skips_fake_row_builder():
    item_id, budget, share, scale, r = "item-1", 0.25, 0.5, 1.0, 3
    done = {row_key(item_id, condition, budget, share, scale, r) for condition in CONDITIONS}
    calls = []

    def fake_row_builder(conditions):
        calls.append(tuple(conditions))
        return list(conditions)

    missing = missing_conditions(done, item_id, budget, share, scale, r, CONDITIONS)
    rows = fake_row_builder(missing) if missing else []
    assert rows == []
    assert calls == []


def test_baseline_rows_are_built_once_at_their_dependency_level():
    done = set()
    built = []
    budgets, shares, scales, r = (0.15, 0.25), (0.25, 0.75), (0.75, 1.5), 3
    for budget in budgets:
        for share in shares:
            for scale in scales:
                missing = missing_conditions(done, "item-1", budget, share, scale, r, CONDITIONS)
                for condition in missing:
                    built.append(row_key("item-1", condition, budget, share, scale, r))
                    done.add(row_key("item-1", condition, budget, share, scale, r))

    assert sum(key[1] == "full" for key in built) == 1
    assert sum(key[1] in {"lowres", "divprune"} for key in built) == len(budgets) * 2
    assert sum(key[1] == "global_only" for key in built) == len(budgets) * len(shares)
    assert row_cell("global_only", 0.25, 0.5, 1.5) == (0.25, 0.5, None, "partial")
    assert row_cell("local_only", 0.25, 0.5, 1.5)[3] == "partial"
