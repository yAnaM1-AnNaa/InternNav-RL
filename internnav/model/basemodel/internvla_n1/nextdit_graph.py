"""Optional fixed-shape inference replay for the DualVLN flow decoder.

The visual encoder and denoising loop have independent graphs. Refill images,
noise and conditioning on every call. Selection and odometry stay outside.
"""
import torch


def encode_rgb(net, images):
    patches = net.rgb_model.get_intermediate_layers(images)[0]
    features = patches.flatten(0, 1).unsqueeze(0)
    memory = net.memory_encoder(features)
    return net.rgb_resampler(torch.cat([features, memory], dim=-1)), patches[-1]


def replay_rgb(net, images):
    """A fixed-shape RGB pair, with a fresh risk grid input on each replay."""
    if net.training or torch.is_grad_enabled() or images.device.type != 'cuda':
        raise ValueError('RGB CUDA replay requires a frozen CUDA inference call')
    key = (images.device, images.dtype, images.shape, images.stride(),
           torch.cuda.current_stream(images.device).cuda_stream, torch.is_inference_mode_enabled(),
           torch.is_autocast_enabled(), torch.get_autocast_dtype('cuda'),
           next(net.rgb_model.parameters()).data_ptr(), next(net.memory_encoder.parameters()).data_ptr(),
           next(net.rgb_resampler.parameters()).data_ptr())
    cache = getattr(net, '_rgb_graph', None)
    if cache is None or cache[0] != key:
        with torch.cuda.device(images.device):
            inputs = images.clone()
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=images.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    encode_rgb(net, inputs)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
                memory, patches = encode_rgb(net, inputs)
            cache = net._rgb_graph = (key, graph, inputs, memory, patches)
    _, graph, inputs, memory, patches = cache
    inputs.copy_(images)
    graph.replay()
    return memory.clone(), patches.clone()


def euler_rollout(net, noise, condition, pos, timesteps, deltas, scale):
    """FlowMatchEulerDiscreteScheduler's fixed-sigma inference update."""
    x = noise
    for t, dt in zip(timesteps, deltas):
        features = net.action_encoder(x)
        features += pos
        if scale is not None:
            features = features.repeat(2, 1, 1)
        y = net.traj_dit(x=features, timestep=t.expand(features.shape[0]), z_latents=condition)
        velocity = net.action_decoder(y)
        if scale is not None:
            unconditional, conditional = velocity.chunk(2)
            velocity = unconditional + scale * (conditional - unconditional)
        x = (x.float() + dt * velocity).to(velocity.dtype)
    return x


class NextDiTGraph:
    """One cache entry per inference agent, serialized by the agent's step lock."""

    def __init__(self, key, net, noise, condition, pos, scheduler, scale):
        self.key = key
        self.noise = noise.clone()
        self.condition = condition.clone()
        self.pos = pos.clone()
        self.timesteps = scheduler.timesteps.to(device=noise.device, dtype=torch.long)
        self.deltas = tuple(torch.diff(scheduler.sigmas).cpu().tolist())
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(noise.device):
            stream = torch.cuda.Stream(device=noise.device)
            stream.wait_stream(torch.cuda.current_stream())
            args = (net, self.noise, self.condition, self.pos, self.timesteps, self.deltas, scale)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    euler_rollout(*args)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode='thread_local'):
                self.output = euler_rollout(*args)

    def replay(self, noise, condition):
        self.noise.copy_(noise)
        self.condition.copy_(condition)
        self.graph.replay()
        # Consumers may retain or modify deltas after this call.
        return self.output.clone()


def replay_denoising(net, noise, condition, pos, scheduler, scale):
    if net.training or torch.is_grad_enabled() or noise.device.type != 'cuda':
        raise ValueError('NextDiT CUDA replay requires a frozen CUDA inference call')
    key = (noise.device, noise.dtype, noise.shape, condition.shape, condition.dtype,
           len(scheduler.timesteps), scale, torch.cuda.current_stream(noise.device).cuda_stream,
           net.action_encoder.weight.data_ptr(), net.action_decoder.weight.data_ptr(),
           torch.is_inference_mode_enabled(), torch.is_autocast_enabled(), torch.get_autocast_dtype('cuda'))
    cache = getattr(net, '_nextdit_graph', None)
    if cache is None or cache.key != key:
        cache = NextDiTGraph(key, net, noise, condition, pos, scheduler, scale)
        net._nextdit_graph = cache
    return cache.replay(noise, condition)
