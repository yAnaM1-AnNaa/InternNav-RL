import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
from scripts.eval import eval_goal_lora
from scripts.train.train_goal_lora import answer_loss, examples


class SmallDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        attention = self.model.layers[0].self_attn = nn.Module()
        attention.q_proj = nn.Linear(8, 8, bias=False)
        attention.v_proj = nn.Linear(8, 8, bias=False)
        self.embedding = nn.Embedding(16, 8)
        self.head = nn.Linear(8, 16, bias=False)

    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        attention = self.model.layers[0].self_attn
        hidden = self.embedding(input_ids)
        logits = self.head(attention.q_proj(hidden) + attention.v_proj(hidden))
        return SimpleNamespace(logits=logits)


def test_outline_checkpoint_does_not_load_as_stepwise_adapter(tmp_path):
    from internnav.model.utils.route_outline import OutlineLoRA
    model = SmallDecoder()
    dest = tmp_path / 'weights.pt'
    for acquired, wrong in ((GoalLoRA, OutlineLoRA), (OutlineLoRA, GoalLoRA)):
        acquired(model, 2).save(dest)
        assert type(acquired.load(model, dest)) is acquired
        with pytest.raises(ValueError, match='adapter'):
            wrong.load(model, dest)


def test_outline_only_exposes_first_view_and_complete_ordered_answer(tmp_path):
    from internnav.model.utils.route_outline import parse_outline
    from scripts.train.outline_examples import outline_examples
    episode = dict(goal='Go left and stop at the window.', steps=[
        dict(target='NEXT Turn left.', image='first.png', outcome='stop'),
        dict(target='NEXT Stop at the window.', image='future.png', outcome='stop'),
        dict(target='DONE', image='final.png'),
    ])
    path = tmp_path / 'routes.jsonl'
    path.write_text(json.dumps(episode), encoding='utf8')
    example, = outline_examples(path)
    assert example.image == tmp_path / 'first.png' and example.history == []
    assert parse_outline(example.target) == ['Turn left.', 'Stop at the window.']
    for bad in ([], ['STOP.'], ['DONE'], [True], ['Go.']*7, ['Go.', 'NEXT Turn'], ['<image>'], ['Go.\nWait.']):
        with pytest.raises(ValueError):
            parse_outline(json.dumps(bad))
    with pytest.raises(ValueError):
        parse_outline(example.target[:-1])


def test_trained_adapter_roundtrip_and_scope(tmp_path):
    torch.manual_seed(0)
    base = SmallDecoder().eval().requires_grad_(False)
    frozen = {name: weight.clone() for name, weight in base.state_dict().items()}
    adapter = GoalLoRA(base, rank=2)
    batch = {'input_ids': torch.tensor([[1, 2]]), 'attention_mask': torch.tensor([[0, 1]])}
    ids = torch.tensor([[3, 4]])
    baseline = answer_loss(base, batch, ids)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.1)
    for _ in range(5):
        optimizer.zero_grad()
        with GoalLoRA.activate(adapter):
            loss = answer_loss(base, batch, ids)
        loss.backward()
        optimizer.step()

    path = tmp_path / 'adapter.pt'
    adapter.save(path)
    reloaded = GoalLoRA.load(base, path)
    assert set(reloaded.state_dict()) == {
        'branches.layer0_q_proj.0.weight',
        'branches.layer0_q_proj.1.weight',
        'branches.layer0_v_proj.0.weight',
        'branches.layer0_v_proj.1.weight',
    }
    assert all(not parameter.requires_grad for parameter in reloaded.parameters())
    with GoalLoRA.activate(adapter):
        trained = answer_loss(base, batch, ids)
    assert trained < baseline

    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match='interrupted'):
            with GoalLoRA.activate(reloaded):
                torch.testing.assert_close(answer_loss(base, batch, ids), trained)
                with GoalLoRA.activate(None):
                    torch.testing.assert_close(answer_loss(base, batch, ids), baseline)
                concurrent = worker.submit(answer_loss, base, batch, ids)
                torch.testing.assert_close(concurrent.result(timeout=5), baseline)
                raise RuntimeError('interrupted')

    torch.testing.assert_close(answer_loss(base, batch, ids), baseline)
    for name, weight in base.state_dict().items():
        torch.testing.assert_close(weight, frozen[name], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in base.parameters())


@pytest.mark.parametrize('backend,attention', [('qwen2.5-vl', 'sdpa'), ('internvla', 'eager')])
def test_real_model_accepts_image_answer_training(tmp_path, monkeypatch, backend, attention):
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('accelerate')
    if backend == 'internvla':
        pytest.importorskip('diffusers')
        from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM, InternVLAN1ModelConfig

        model_class, config_class = InternVLAN1ForCausalLM, InternVLAN1ModelConfig
    else:
        model_class = transformers.Qwen2_5_VLForConditionalGeneration
        config_class = transformers.Qwen2_5_VLConfig
    config = config_class(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        image_token_id=124,
        video_token_id=125,
        vision_start_token_id=122,
        vision_end_token_id=123,
        rope_scaling={'type': 'mrope', 'mrope_section': [1, 1, 2]},
        vision_config={
            'depth': 1,
            'hidden_size': 32,
            'intermediate_size': 64,
            'num_heads': 4,
            'out_hidden_size': 32,
            'patch_size': 2,
            'spatial_merge_size': 1,
            'temporal_patch_size': 2,
        },
        attn_implementation=attention,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    original = model_class(config)
    original.save_pretrained(tmp_path)
    if backend == 'internvla':
        config_file = tmp_path / 'config.json'
        config_data = json.loads(config_file.read_text(encoding='utf-8'))
        config_file.write_text(json.dumps(dict(config_data, system1='navdp-async')), encoding='utf-8')
    processor = object()
    monkeypatch.setattr(transformers.AutoProcessor, 'from_pretrained', lambda *args: processor)
    model, loaded_processor = load_goal_model(tmp_path, backend=backend, device='cpu', attn_implementation=attention)
    assert loaded_processor is processor
    assert type(model) is model_class
    assert not model.training
    assert all(not weight.requires_grad for weight in model.parameters())
    assert model.config._attn_implementation == attention
    for name, weight in model.state_dict().items():
        torch.testing.assert_close(weight, original.state_dict()[name], rtol=0, atol=0)
    batch = {
        'input_ids': torch.tensor([[122, 124, 124, 124, 124, 123, 3]]),
        'attention_mask': torch.ones(1, 7, dtype=torch.long),
        'pixel_values': torch.randn(4, 24),
        'image_grid_thw': torch.tensor([[1, 2, 2]]),
    }
    adapter = GoalLoRA(model, rank=2)
    with GoalLoRA.activate(adapter):
        loss = answer_loss(model, batch, torch.tensor([[5, 2]]))
    loss.backward()
    assert torch.isfinite(loss)
    assert adapter.branches['layer0_v_proj'][1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_heldout_evaluation_reports_answer_loss_and_greedy_action(tmp_path, monkeypatch):
    path = tmp_path / 'holdout.jsonl'
    episodes = [
        {
            'goal': 'Find the chair',
            'steps': [
                {'target': 'NEXT Move through the doorway', 'outcome': 'blocked', 'image': 'door.jpg'},
                {'target': 'DONE', 'image': 'chair.jpg'},
            ],
        },
        {'goal': 'Find the exit', 'steps': [{'target': 'BLOCKED', 'image': 'hall.jpg'}]},
    ]
    path.write_text('\n'.join(map(json.dumps, episodes)), encoding='utf-8')
    heldout = list(examples(path))
    assert heldout[0].history == []
    assert heldout[1].history == [{'step': 'Move through the doorway', 'outcome': 'blocked'}]
    assert heldout[2].history == []
    moved = eval_goal_lora.control_inputs(heldout, 'rotate-goals')
    assert [row.goal for row in moved] == ['Find the exit', 'Find the exit', 'Find the chair']
    assert all(row._replace(goal=old.goal) == old for row, old in zip(moved, heldout))
    with pytest.raises(ValueError, match='two different destinations'):
        eval_goal_lora.control_inputs(heldout[:2], 'rotate-goals')
    assert not any(row.history for row in eval_goal_lora.control_inputs(heldout, 'no-history'))
    assert eval_goal_lora.control_inputs(heldout, 'rotate-images')[0].image == heldout[1].image
    monkeypatch.setattr(eval_goal_lora, 'prepare_example', lambda *args: ({}, torch.ones(1, 2)))
    monkeypatch.setattr(eval_goal_lora, 'answer_loss', lambda *args: torch.tensor(0.75))
    from internnav.model.utils import goal_planner

    replies = iter(['NEXT Turn left', 'DONE', 'There is no exit'])
    monkeypatch.setattr(goal_planner, 'generate_decision', lambda *args: next(replies))
    result = eval_goal_lora.score(SimpleNamespace(device='cpu'), None, heldout, {'base': None}, 0)['base']
    assert result['overall']['mean_answer_ce'] == 0.75
    assert result['overall']['token_weighted_answer_ce'] == 0.75
    assert result['overall']['action_accuracy'] == 2 / 3
    assert result['overall']['exact_match'] == 1 / 3
    assert result['overall']['done_precision'] == result['overall']['done_recall'] == 1
    assert result['overall']['all_recorded_steps_exact'] == 0
    assert result['by_action']['NEXT']['action_accuracy'] == 1.0
    assert result['by_action']['BLOCKED']['generated_actions']['INVALID'] == 1
    assert result['by_action']['DONE']['exact_match'] == 1.0
