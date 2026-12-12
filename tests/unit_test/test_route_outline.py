import json
from types import SimpleNamespace

import pytest
import torch

from scripts.eval.outline_diagnostics import commands, decode, evaluate


def test_outline_end_is_format_success_not_endpoint_success():
    rows = [
        dict(line=i, instruction='Turn left and go.', scene='a', route=str(i),
             reference=['NEXT Turn left.', 'NEXT Go.', 'DONE'],
             answers=dict(gray='not a list', rgb=json.dumps(['Turn left.', 'Go.'])))
        for i in (1, 2)
    ]
    controls = [dict(mode='self_history', step_index=j, episode_line=r['line'], scene_id='a',
                     route_id=r['route'], expected=action, generated=action, input_goal=r['instruction'])
                for r in rows for j, action in enumerate(r['reference'])]
    result = evaluate(rows, stepwise=controls)
    assert result['routes'] == 2 and result['instructions'] == 2
    assert result['exact_counts'] == dict(sentence=0, stepwise=2, gray=0, rgb=2)
    assert result['route_macro']['gray']['other_end'] == 1
    assert commands('["Turn left.", ""]') == ['INVALID']
    controls[1]['route_id'] = '3'
    with pytest.raises(ValueError, match='Mismatched'):
        evaluate(rows, stepwise=controls)
    with pytest.raises(ValueError, match='duplicate'):
        evaluate(rows*2)


def test_outline_decode_uses_left_padding_and_strips_the_whole_prompt():
    def generate(input_ids, attention_mask, **kwargs):
        assert input_ids.tolist() == [[99, 2], [1, 2]]
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        assert not kwargs['do_sample'] and kwargs['max_new_tokens'] > 1
        return torch.cat([input_ids, torch.tensor([[4], [5]])], dim=1)

    processor = SimpleNamespace(tokenizer=SimpleNamespace(
        pad_token_id=99, batch_decode=lambda x, **kw: x.tolist()))
    model = SimpleNamespace(config=None, generate=generate, device='cpu')
    rows = [dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones((1, len(ids))),
                 pixel_values=torch.zeros(1, 1), image_grid_thw=torch.zeros(1, 3))
            for ids in ([2], [1, 2])]
    assert decode(model, processor, rows) == [[4], [5]]
