import numpy as np

from src.evaluate import misses_by_slide, predict_pcam, summarize


def test_summary_counts_every_kind_of_error():
    out = summarize(np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.9, 0.8, 0.3]))
    counts = [out[k] for k in ('true_negatives', 'false_positives', 'false_negatives', 'true_positives')]
    assert counts == [2, 1, 1, 1]
    assert out['sensitivity'] == 0.5 and out['specificity'] == 0.6667 and out['accuracy'] == 0.6


def test_misses_are_counted_per_slide():
    slides = ['a'] * 10 + ['b'] * 10 + ['normal'] * 5
    labels = np.array([1] * 20 + [0] * 5)
    probabilities = np.concatenate([np.full(10, 0.9), np.full(6, 0.1), np.full(4, 0.9), np.full(5, 0.1)])
    assert misses_by_slide(labels, probabilities, slides) == {
        'slides': 3, 'slides_with_tumor': 2, 'slides_missing_under_10_percent': 1, 'slides_missing_over_half': 1}


def test_chunked_prediction_matches_one_pass(tiny_cnn):
    tiles = np.random.default_rng(0).integers(0, 256, (10, 96, 96, 3), dtype=np.uint8)
    np.testing.assert_allclose(predict_pcam(tiny_cnn, tiles, chunk=4), predict_pcam(tiny_cnn, tiles), atol=1e-5)
