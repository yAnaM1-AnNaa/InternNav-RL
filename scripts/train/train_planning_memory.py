"""Fit the DualVLN path and latent compressors on ordered, expert-labelled planning calls."""
import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor

from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter


def teacher_step(model, inputs, target_ids, prefix):
    """Predict the expert reply; capture query states before the first teacher token."""
    prompt_ids = model.planning_input_ids(inputs['input_ids'], prefix)
    end = prompt_ids.shape[1]
    ids = torch.cat((prompt_ids, target_ids), dim=1)
    states = []

    def capture(module, args, output):
        states.append(output[0][:, end - model.get_n_query():end].detach().clone())

    hook = model.get_model().register_forward_hook(capture)
    try:
        batch = dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids))
        output = model(**batch, plan_prefix=prefix, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    logits = output.logits[:, end - 1:-1, :].float()
    return F.cross_entropy(logits.flatten(0, 1), target_ids.flatten()), states[0]


def make_inputs(processor, root, step, device, size):
    # The manifest lists exactly the visual history selected for this planning call, current image last.
    images = []
    for filename in step['images']:
        with Image.open(root / filename) as image:
            images.append(image.convert('RGB').resize(size))
    if not images:
        raise ValueError('Each planning call requires at least its current image')
    prompt = ("You are an autonomous navigation assistant. Your task is to " + step['instruction']
              + " Where should you go next to stay on track? Please output the next waypoint's coordinates"
              + " in the image. Please output STOP when you have successfully completed the task.")
    content = [{'type': 'text', 'text': prompt}]
    if len(images) > 1:
        content.append({'type': 'text', 'text': ' These are your historical observations: '})
        content.extend({'type': 'image', 'image': image} for image in images[:-1])
    content.extend([{'type': 'text', 'text': ' you can see '}, {'type': 'image', 'image': images[-1]},
                    {'type': 'text', 'text': '.'}])
    text = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors='pt').to(device)
    answer = step['target'].strip()
    if re.fullmatch(r'(?:STOP|\d+\s+\d+)', answer) is None:
        raise ValueError('Expected an expert STOP or a row/column pixel coordinate')
    ids = processor.tokenizer.encode(answer, add_special_tokens=False) + [processor.tokenizer.eos_token_id]
    return inputs, torch.tensor([ids], device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--episodes', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resize', type=int, nargs=2, default=(384, 384), metavar=('W', 'H'))
    args = parser.parse_args()
    if args.epochs < 1 or args.width < 1:
        parser.error('epochs and width must be positive')
    dtype = torch.bfloat16 if torch.device(args.device).type == 'cuda' else torch.float32
    model = InternVLAN1ForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    model.requires_grad_(False)
    if model.get_n_query() != 4:
        parser.error('requires a four-query checkpoint')
    processor = AutoProcessor.from_pretrained(args.model)
    adapter = PlanningMemoryAdapter(model.config.hidden_size, args.width).to(args.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    updates = 0
    path_reads = 0
    for epoch in range(args.epochs):
        total_loss = 0.
        count = 0
        with args.episodes.open(encoding='utf-8') as manifest:
            for line in manifest:
                if not line.strip():
                    continue
                memory = PlanningMemory(adapter)
                index = 0
                pending = []
                # Limit activation memory. Detached history survives each optimization window.
                for step in json.loads(line)['steps']:
                    for pose in step.get('poses') or [None]:
                        memory.observe(index, pose)
                        index += 1
                    prefix, path = memory.prepare(index - 1)
                    path_reads += int(path is not None)
                    inputs, target = make_inputs(processor, args.episodes.parent, step, args.device, args.resize)
                    loss, states = teacher_step(model, inputs, target, prefix)
                    memory.commit(index - 1, path, states.float())
                    if loss.requires_grad:
                        pending.append(loss)
                        total_loss += loss.detach().item()
                        count += 1
                    if len(pending) == 2:
                        optimizer.zero_grad()
                        torch.stack(pending).mean().backward()
                        optimizer.step()
                        pending.clear()
                        # Truncate the backward graph at the optimizer boundary.
                        memory.detach_history()
                        updates += 1
                if pending:
                    optimizer.zero_grad()
                    torch.stack(pending).mean().backward()
                    optimizer.step()
                    updates += 1
        if not count:
            raise ValueError('No supervised memory reads: provide episodes with at least two planning calls')
        print(f'epoch={epoch + 1} memory_reads={count} mean_step_loss={total_loss / count:.5f}')
    if not path_reads:
        raise ValueError('No valid odometry segments to supervise the path compressor')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu() for k, v in adapter.state_dict().items()}, str(args.output))
    print(f'Saved {args.output} after {updates} updates')


if __name__ == '__main__':
    main()
