import copy
import os
import threading
import time
from contextlib import nullcontext

import cv2
import imageio
import numpy as np
import torch
from gym import spaces
from PIL import Image

from internnav.agent.base import Agent
from internnav.configs.agent import AgentCfg
from internnav.configs.model.base_encoders import ModelCfg
from internnav.model import get_config, get_policy
from internnav.model.utils.misc import set_random_seed
from internnav.model.utils.vln_utils import S1Input, S1Output, S2Input, S2Output


from internnav.model.basemodel.internvla_n1.planning_memory import isaac_planar_pose
from internnav.utils.latent_planner import LatestLatentPlanner
from internnav.utils.sys1_inputs import Sys1Inputs
from internnav.utils.trajectory_metrics import trajectory_prefix_error


@Agent.register('internvla_n1')
class InternVLAN1Agent(Agent):
    observation_space = spaces.Box(
        low=0.0,
        high=1.0,
        shape=(256, 256, 1),
        dtype=np.float32,
    )

    def __init__(self, config: AgentCfg):
        super().__init__(config)
        set_random_seed(0)
        vln_sensor_config = self.config.model_settings
        self._model_settings = ModelCfg(**vln_sensor_config)
        self.device = torch.device(self._model_settings.device)
        self.mode = getattr(self._model_settings, 'infer_mode', 'sync')
        self.sys2_max_forward_step = getattr(self._model_settings, 'sys2_max_forward_step', 8)

        policy = get_policy(self._model_settings.policy_name)
        policy_config = get_config(self._model_settings.policy_name)
        model_config = {'model': self._model_settings.model_dump()}
        self.policy = policy(config=policy_config(model_cfg=model_config))
        self.policy.eval()

        self.camera_intrinsic = self.get_intrinsic_matrix(
            self._model_settings.width, self._model_settings.height, self._model_settings.hfov
        )

        self.episode_step = 0
        self.episode_idx = 0
        self.look_down = False

        # for async dual sys
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None
        self.dual_forward_step = 0
        self.sys1_infer_times = 0

        self.sys1_depth_threshold = 5.0
        self.sys1_forward_step = 4

        self.s1_input = S1Input()
        self.s2_input = S2Input()
        self.s2_output = S2Output()
        self.s1_output = S1Output()

        self._planner = LatestLatentPlanner.from_environment()
        self._s1_inputs = Sys1Inputs(self.device)
        self._previous_trajectory = None
        self._step_lock = threading.Lock()
        self._last_s2_step = -self.sys2_max_forward_step

        # vis debug
        self.vis_debug = vln_sensor_config['vis_debug']
        if self.vis_debug:
            self.debug_path = vln_sensor_config['vis_debug_path']
            os.makedirs(self.debug_path, exist_ok=True)
            self.fps_writer = imageio.get_writer(f"{self.debug_path}/fps_{self.episode_idx}.mp4", fps=5)
            self.fps_writer2 = imageio.get_writer(f"{self.debug_path}/fps_{self.episode_idx}_dp.mp4", fps=5)
            self.output_pixel = None

    def reset(self, reset_index=None, *, preserve_memory=False):
        with self._step_lock:
            self._planner.reset()
            self._reset_state(reset_index, preserve_memory=preserve_memory)

    def _reset_state(self, reset_index=None, *, preserve_memory=False):
        self._last_s2_step = -self.sys2_max_forward_step
        self._previous_trajectory = None
        self._s1_inputs.reset()
        if reset_index is not None:
            self.episode_idx += 1
            if self.vis_debug:
                self.fps_writer.close()
                self.fps_writer2.close()
        else:
            self.episode_idx = -1

        self.episode_step = 0
        self.look_down = False
        self.s1_input = S1Input()
        self.s2_input = S2Input()
        self.s2_output = S2Output()
        self.s1_output = S1Output()

        # for async dual sys
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None
        self.dual_forward_step = 0
        self.sys1_infer_times = 0

        # Reset s2 agent
        self.policy.reset(preserve_memory=preserve_memory)

        if self.vis_debug:
            self.fps_writer = imageio.get_writer(f"{self.debug_path}/fps_{self.episode_idx}.mp4", fps=5)
            self.fps_writer2 = imageio.get_writer(f"{self.debug_path}/fps_{self.episode_idx}_dp.mp4", fps=5)

    def get_intrinsic_matrix(self, width, height, hfov) -> np.ndarray:
        width = width
        height = height
        fov = hfov
        fx = (width / 2.0) / np.tan(np.deg2rad(fov / 2.0))
        fy = fx  # Assuming square pixels (fx = fy)
        cx = (width - 1.0) / 2.0
        cy = (height - 1.0) / 2.0

        intrinsic_matrix = np.array(
            [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        return intrinsic_matrix

    def _infer_plan(self, rgb, depth, pose, instruction, index, frame):
        stream = getattr(self, '_s2_stream', None)
        if stream is None and self.device.type == 'cuda':
            stream = torch.cuda.Stream(device=self.device)
            self._s2_stream = stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            try:
                plan = self.policy.s2_step(rgb, depth, pose, instruction, self.camera_intrinsic, frame=frame)
            finally:
                if stream is not None:
                    stream.synchronize()
        plan.idx = index
        plan.rgb_memory = rgb
        plan.depth_memory = depth
        return plan

    def should_infer_s2(self, mode="partial_async"):
        if mode not in ('sync', 'partial_async'):
            raise ValueError(f'Invalid mode: {mode}')
        gap = 1 if mode == 'sync' else self.sys2_max_forward_step
        return self._planner.can_submit and self.episode_step - self._last_s2_step >= gap

    def step(self, obs):
        with self._step_lock:
            return self._step(obs)

    def _step(self, obs):
        mode = self.mode  # 'sync', 'partial_async'
        captured_at = time.monotonic()

        obs = obs[0]  # do not support batch_env currently?
        rgb = obs['rgb']
        depth = obs['depth']
        instruction = obs['instruction']
        pose = isaac_planar_pose(obs.get('globalgps'), obs.get('globalrotation'))

        had_result = self._planner.has_result
        submitted = False
        if self.should_infer_s2(mode):
            # Reserve the frame before another observation can enter the timeline.
            frame = self.policy.capture_s2_frame(rgb, pose=pose)
            history = getattr(self.policy, '_visual_history', None)
            if history is not None and history.landmarks is not None:
                with self.policy._history_lock:
                    history.reserve(frame, self.policy.num_history)
            submitted = self._planner.submit(
                self._infer_plan, rgb.copy(), depth.copy(), pose, instruction, self.episode_step, frame,
                source_tick=self.episode_step, captured_at=captured_at,
            )
            if submitted:
                self._last_s2_step = self.episode_step
        else:
            self.policy.step_no_infer(rgb, depth, pose)

        # Cold start at the beginning of each task step (after __init__ or reset):
        # stand still for one step while S2 computes the initial latent in the background.
        if mode != 'sync' and not had_result and submitted:
            return self._finish_tick([-1], 'cold_start', submitted=submitted)

        try:
            _, plan, timing = self._planner.take_snapshot(wait_idle=(mode == 'sync'))
        except RuntimeError:
            self._last_s2_step = -self.sys2_max_forward_step
            raise
        if plan is None:
            return self._finish_tick([0], 'stop', timing=timing, submitted=submitted)
        stale = self._planner.stale_reason(timing, self.episode_step)
        if stale:
            self._last_s2_step = -self.sys2_max_forward_step
            return self._finish_tick([-1], 'stale_plan', timing=timing, submitted=submitted, reason=stale)
        self.s2_output = plan
        self.output_pixel = copy.deepcopy(plan.output_pixel)
        self.look_down = False
        system1_type = getattr(
            getattr(self.policy, 'model', None), 'get_system1_type', lambda: ''
        )()
        use_async_s1 = mode != 'sync' or 'async' in system1_type
        started = time.monotonic()
        if use_async_s1:
            rgbs, depths = self._s1_inputs.prepare(plan, rgb, depth, nextdit='nextdit' in system1_type,
                                                   depth_scale=10.0, depth_cap=self.sys1_depth_threshold)
        else:
            rgbs, depths = rgb, None if 'nextdit' in system1_type else depth * 10000.0

        pose_kwargs = {} if pose is None else {'pose': pose}
        selector = getattr(self.policy, '_trajectory_selector', None)
        if getattr(selector, 'needs_plan_source', False):
            pose_kwargs['plan_source'] = timing.source_tick if timing else None
        self.s1_output = self.policy.s1_step_latent(rgbs, depths, plan.output_latent, **pose_kwargs)
        s1_ms = (time.monotonic() - started) * 1000
        selection = getattr(self.s1_output, 'trajectory_metrics', None) or {}
        tick_metrics = {'timing': timing, 'submitted': submitted, 's1_ms': s1_ms, 'selection': selection}

        self.sys1_infer_times += 1
        self.dual_forward_step = self.episode_step - self._last_s2_step
        if selection.get('blocked'):
            self._last_s2_step = -self.sys2_max_forward_step
            return self._finish_tick([-1], 'blocked', **tick_metrics)
        stale = self._planner.stale_reason(timing, self.episode_step)
        if stale:
            self._last_s2_step = -self.sys2_max_forward_step
            if selector is not None:
                selector.reset()
            return self._finish_tick([-1], 'stale_plan', reason=stale, **tick_metrics)

        # Execute one action from the continuous proposal and replan at the next observation.
        action = self.s1_output.idx[:1] or [-1]

        # Visualization
        if self.vis_debug:
            vis = rgb.copy()
            vis = cv2.putText(vis, str(action[0]), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if self.output_pixel is not None:
                pixel = self.output_pixel
                vis = cv2.putText(
                    vis,
                    f"{pixel[1]}, {pixel[0]} ({self.s2_output.idx})",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.circle(vis, (pixel[1], pixel[0]), 5, (0, 255, 0), -1)
                self.output_pixel = None
            self.fps_writer.append_data(vis)

            if self.s1_output.vis_image is not None:
                Image.fromarray(self.s1_output.vis_image).save(
                    os.path.join("./vis_debug_pix/", f"ttttt_{self.episode_step}.png")
                )
                self.fps_writer2.append_data(self.s1_output.vis_image)

        status = 'hold' if action == [-1] else 'trajectory'
        return self._finish_tick(action, status, trajectory=getattr(self.s1_output, 'trajectory', None),
                                 pose=pose, **tick_metrics)

    def _finish_tick(self, action, status, *, trajectory=None, pose=None, **metrics):
        error = None
        measured = (status == 'trajectory' and trajectory is not None and np.isfinite(trajectory).all()
                    and pose is not None and np.isfinite(pose).all())
        previous = getattr(self, '_previous_trajectory', None)
        if measured and previous is not None:
            error = trajectory_prefix_error(*previous, trajectory, pose)
        event = self._planner.finish_tick(self.episode_step, status, trajectory_prefix_error_m=error, **metrics)
        if event['status'] == 'stop':
            action = [0]
        else:
            self.episode_step += 1
            if status == 'trajectory':
                self._previous_trajectory = (trajectory, pose) if measured else None
        return [{'action': action, 'ideal_flag': True, 'status': event['status'], 'metrics': event}]
