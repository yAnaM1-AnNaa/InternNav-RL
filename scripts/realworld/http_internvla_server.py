import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml
from flask import Flask, jsonify, request
from PIL import Image
from internnav.utils.instruction_task import InstructionTask as Task

CAMERA_INTRINSIC = np.array(
    [[386.5, 0.0, 328.9, 0.0], [0.0, 386.5, 244.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)


def create_app(agent, task, *, planner=None):
    from threading import Lock

    from internnav.utils.episode_trace import EpisodeTrace
    app = Flask(__name__)
    request_lock = Lock()
    started = False
    trace = None
    if getattr(task, 'needs_plan', False) and planner is None:
        from internnav.model.utils.goal_planner import GoalPlanner
        planner = GoalPlanner(agent)

    def terminal():
        trace.finish(task)
        report = task.report() if hasattr(task, 'report') else {'step_outcomes': task.step_outcomes}
        return jsonify(discrete_action=[0], task_completed=True, **report)

    @app.route('/eval_dual', methods=['POST'])
    def eval_dual():
        # The task, planner and trace belong to the same single robot session.
        with request_lock:
            return handle_request()

    def handle_request():
        nonlocal started, trace
        now = time.monotonic()
        metadata = json.loads(request.form['json'])
        pose = metadata.get('odom')
        if pose is not None:
            try:
                pose = np.asarray(pose, dtype=np.float64)
            except (ValueError, TypeError):
                return jsonify(error='odom must be [x, y, yaw]'), 400
            if pose.shape != (3,) or not np.isfinite(pose).all():
                return jsonify(error='odom must be a finite [x, y, yaw]'), 400
        if metadata['reset'] or not started:
            trace = EpisodeTrace(metadata.get('path_key', task.name), scene_id=metadata.get('scene_id'))
            task.reset(now)
            agent.reset()
            started = True

        changed = task.update(now)
        if task.completed:
            return terminal()
        if changed:
            agent.reset(preserve_memory=True)

        image = np.asarray(Image.open(request.files['image'].stream).convert('RGB'))
        if getattr(task, 'needs_plan', False):
            task.plan(planner, image)
            if task.completed:
                return terminal()
            # Request a fresh observation after slow high-level inference.
            return jsonify(discrete_action=[0], subtask=task.instruction(), cold_start=True)
        depth = np.asarray(Image.open(request.files['depth'].stream).convert('I'), dtype=np.float32) / 10000.0
        inputs = (image, depth, pose, task.instruction(), CAMERA_INTRINSIC)
        result = agent.step(*inputs)
        trace.tick(getattr(result, 'metrics', None))
        status = getattr(result, 'status', None)
        feedback = {'blocked': status == 'blocked'} if hasattr(task, 'needs_plan') else {}
        if result.output_action == [-1]:
            # Cold start: hold the robot stationary until this step's first S2 plan is ready,
            # unless the deadline itself elapsed while handling this request.
            if task.update(time.monotonic(), stopped=False, **feedback):
                if task.completed:
                    return terminal()
                agent.reset(preserve_memory=True)
                return jsonify(discrete_action=[0])
            if status in ('blocked', 'stale_plan', 'hold'):
                return jsonify(discrete_action=[0], status=status)
            return jsonify(discrete_action=[0], cold_start=True)
        if task.update(time.monotonic(), stopped=result.output_action == [0], **feedback):
            if task.completed:
                return terminal()
            agent.reset(preserve_memory=True)
            return jsonify(discrete_action=[0])

        response = {'trajectory': result.output_trajectory.tolist()}
        if result.output_pixel is not None:
            response['pixel_goal'] = result.output_pixel
        return jsonify(response)

    return app


def main():
    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
    # If the task keep interrupt, larger task time in the yaml file.
    parser = argparse.ArgumentParser()
    cache = Path(os.environ.get('MODELSCOPE_CACHE', 'checkpoints'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model_path', default=str(cache / 'InternVLA-N1'))
    parser.add_argument('--resize_w', type=int, default=384)
    parser.add_argument('--resize_h', type=int, default=384)
    parser.add_argument('--num_history', type=int, default=8)
    parser.add_argument('--plan_step_gap', type=int, default=4)
    parser.add_argument('--port', type=int, default=5801)
    data_root = os.environ.get('DATA_ROOT')
    default_instruction_file = (
        Path(data_root) / 'InternNav-RL/scripts/realworld/instructions.yaml'
        if data_root
        else Path(__file__).with_name('instructions.yaml')
    )
    parser.add_argument('--instruction_file', type=Path, default=default_instruction_file)
    parser.add_argument('--task_name', default=None, help='Task in the YAML; defaults to the first one')
    parser.add_argument('--goal', help='Autonomously decompose a goal instead of reading a scripted route')
    args = parser.parse_args()

    tasks = ({'online': {'goal': args.goal}} if args.goal is not None else
             yaml.safe_load(args.instruction_file.read_text(encoding='utf-8')))
    if not tasks:
        parser.error(f'no tasks in {args.instruction_file}')
    name = args.task_name or next(iter(tasks))
    if name not in tasks:
        parser.error(f'unknown task {name!r}; choose from: {", ".join(tasks)}')

    if 'goal' in tasks[name]:
        from internnav.model.utils.goal_planner import GoalTask
        task = GoalTask(name, tasks[name])
    else:
        task = Task(name, tasks[name])
    print(f'Loaded task {name!r}')

    # One agent and one task state are shared by the route.
    create_app(InternVLAN1AsyncAgent(args), task).run(host='0.0.0.0', port=args.port, threaded=False)


if __name__ == '__main__':
    main()
