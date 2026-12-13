from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.train.fit_language_outlines import load_corpus, lr_scale, pack, predict
from scripts.train.outline_examples import steps_from_cuts


def examples():
    # 9 is an image placeholder. 0 also occurs in a real sequence to stress the padding mask.
    return [dict(prompt=[4, 9, 3], target=[0, 2]), dict(prompt=[9, 5], target=[7, 4, 7, 2])]


def test_right_padding_causal_positions_and_eos():
    ids, valid, keep, labels = pack(examples(), 0, 'cpu')
    assert ids.tolist() == [[4, 9, 3, 0, 2, 0], [9, 5, 7, 4, 7, 2]]
    assert valid.tolist() == [[1, 1, 1, 1, 1, 0], [1]*6]
    assert ids[keep].tolist() == [3, 0, 5, 7, 4, 7]
    assert labels.tolist() == [0, 2, 7, 4, 7, 2]
    with pytest.raises(ValueError):
        pack([dict(prompt=[], target=[3])], 0, 'cpu')


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 4)

    def forward(self, inputs_embeds, attention_mask, position_ids, **kwargs):
        assert position_ids.shape == (3, *attention_mask.shape)
        return ((inputs_embeds * attention_mask.unsqueeze(-1)).cumsum(dim=1),)


def test_batch_singleton_parity_and_backward():
    torch.manual_seed(42)

    def positions(ids, grid, videos, seconds, mask):
        assert grid.shape == (len(ids), 3)
        return torch.zeros(3, *mask.shape), None

    model = SimpleNamespace(device='cpu', model=Decoder(), config=SimpleNamespace(image_token_id=9),
                            lm_head=nn.Linear(4, 10), get_rope_index=positions)
    image = torch.ones((1, 3), dtype=torch.long), torch.ones((1, 4))
    batched, labels = predict(model, examples(), 0, image)
    logits = torch.cat([predict(model, [x], 0, image)[0] for x in examples()])
    torch.testing.assert_close(batched, logits)
    nn.functional.cross_entropy(batched, labels).backward()
    grad = model.model.embed_tokens.weight.grad
    assert grad[4].abs().sum() > 0
    assert grad[9].abs().sum() == 0  # Replaced by visual features.
    with pytest.raises(ValueError):
        predict(model, examples(), 0, (image[0], image[1].repeat(2, 1)))


def test_outline_limits_and_learning_rate():
    assert steps_from_cuts('Go right. Turn left.', [2]) == (['Go right.', 'Turn left.'], None)
    assert steps_from_cuts('Walk to the bench.', [None])[1] == 'unprojected'
    assert steps_from_cuts('Walk to the bench.', list(range(1, 7)))[1] == 'over_six'
    assert steps_from_cuts('STOP', [])[1] == 'protocol'
    assert lr_scale(3, 100) == 1.
    assert lr_scale(100, 100) == pytest.approx(.1)
    assert all(0 < lr_scale(i, 100) <= 1 for i in range(1, 101))
    with pytest.raises(ValueError):
        lr_scale(0, 10)


def test_train_dev_overlap_is_rejected(tmp_path, monkeypatch):
    import json
    from scripts.eval.predict_start_outlines import digest
    from scripts.train import fit_language_outlines as training

    monkeypatch.setattr(training, 'tokenizer_identity', lambda path: {})
    config = dict(processor={}, image='gray128_384', version=1, splits={})
    for split in ('train', 'dev'):
        file = tmp_path/(split+'.json')
        file.write_text(json.dumps([dict(uid='room/1/1')]))
        config['splits'][split] = dict(sha256=digest(file), encoded=1)
    (tmp_path/'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_corpus(tmp_path, 'fake')
