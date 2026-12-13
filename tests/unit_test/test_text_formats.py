import pytest

from internnav.model.utils.instruction_spans import words
from scripts.eval.score_text_formats import bce_gap, overlap
from scripts.train.fit_text_formats import FORMATS, transform, variant


def test_format_interventions_preserve_contractions_and_joiners():
    text = "Walk, then go LEFT! Don't re-enter."
    assert transform(text, 'lower') == "walk, then go left! don't re-enter."
    assert transform(text, 'unmarked') == "Walk  then go LEFT  Don't re-enter "
    assert transform(text, 'plain') == "walk  then go left  don't re-enter "
    assert all(words(text) == words(transform(text, mode)) for mode in FORMATS)
    with pytest.raises(ValueError):
        transform(text, 'unknown')


def test_epoch_assignments_are_stable_per_key_and_use_all_variants():
    keys = [('scene', str(i), '1') for i in range(400)]
    first = [variant(key, 42, 2) for key in keys]
    assert set(first) == set(FORMATS)
    assert first[::-1] == [variant(key, 42, 2) for key in reversed(keys)]
    assert first != [variant(key, 42, 3) for key in keys]


def test_duplicate_control_excludes_both_copies_and_overlapping_labels():
    counts, keep = overlap({'go'}, ['go', 'Turn left', 'turn  left', 'stop'], [[], [1], [], []])
    assert counts == dict(known=1, repeated=2, duplicate_groups=1, conflicting_labels=1, unique_unseen=1)
    assert keep == [False, False, False, True]


def test_gap_loss_resamples_denominator_by_scene():
    def entry(scene, gaps):
        return dict(scene=scene, scores=dict(control=dict(gaps=gaps, nll=10.), augment=dict(gaps=gaps, nll=5.)))
    result = bce_gap([entry('a', 10), entry('b', 40)])
    assert result['delta'] == pytest.approx(-.2)
    assert result['ci95'] == pytest.approx([-.5, -.125])
