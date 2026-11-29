"""CPU checks for pruning-selector inspection tables and figures."""
import matplotlib.pyplot as plt
import pandas as pd

from adaloop.analysis.pruning_inspection import _selection_frame, plot_pruning_selection


def test_selection_frame_marks_kept_grid_tokens() -> None:
    table = _selection_frame("divprune", [0, 3], (2, 2), 4)

    assert table[["row", "column"]].values.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert table.kept.tolist() == [True, False, False, True]
    print("PASS pruning_inspection: selected visual tokens retain their grid positions")


def test_plot_pruning_selection_draws_one_panel_per_method() -> None:
    table = pd.concat([
        _selection_frame("divprune", [0, 3], (2, 2), 4),
        _selection_frame("uniform", [1, 2], (2, 2), 4),
    ], ignore_index=True)

    figure = plot_pruning_selection(table)
    figure.canvas.draw()

    assert len(figure.axes) == 2
    assert [axis.get_title() for axis in figure.axes] == ["divprune", "uniform"]
    plt.close(figure)
    print("PASS pruning_inspection: one kept-token panel is drawn per selector")
