from qafe.core.foveate import crop_box, thumbnail_size, visual_tokens
from qafe.core.select import random_window, relevance_window


def test_token_geometry_and_crop_bounds():
    size = thumbnail_size((1200, 800), 32)
    assert abs(visual_tokens(size) - 32) <= 4
    box = crop_box((1200, 800), (0, 0), 48, aspect=100)
    assert 0 <= box[0] < box[2] <= 1200
    assert 0 <= box[1] < box[3] <= 800
    assert (box[2] - box[0]) / (box[3] - box[1]) <= 4
    assert abs(visual_tokens((box[2] - box[0], box[3] - box[1])) - 48) <= 8


def test_seeded_and_relevant_windows():
    assert random_window(10, 8, 2, 3, 7) == random_window(10, 8, 2, 3, 7)
    scores = [[0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0], [5.0, 6.0, 0.0, 0.0]]
    assert relevance_window(scores, 2, 2) == (1, 0)


def test_crop_never_exceeds_token_target():
    for size in [(1200, 800), (640, 480), (333, 1000), (2000, 300)]:
        for target in [1, 5, 12, 24, 30, 48, 77]:
            box = crop_box(size, (size[0] / 2, size[1] / 2), target)
            tokens = visual_tokens((box[2] - box[0], box[3] - box[1]))
            assert tokens <= target, (size, target, tokens)
            assert tokens >= 0.6 * min(target, (size[0] // 40) * (size[1] // 40)), (size, target, tokens)
