import numpy as np
from internutopia.core.task.metric import BaseMetric

from ..configs.metrics.vln_pe_metrics import VLNPEMetricCfg
from ..configs.tasks.vln_eval_task import VLNEvalTaskCfg

XY_DISTANCE_CLOSE_THRESHHOLD = 1.0


@BaseMetric.register('VLNPEMetric')
class VLNPEMetrics(BaseMetric):
    """
    Calculate the success of this episode
    """

    def __init__(self, config: VLNPEMetricCfg, task_config: VLNEvalTaskCfg):  # runtime get data
        self.config = config
        super().__init__(config, task_config)
        self.success_distance = self.config.success_distance
        self.path_data = task_config.data
        self.shortest_path_length = self.path_data['info']['geodesic_distance']
        self.goal_position = np.asarray(self.path_data['reference_path'][-1])
        self.reset()

    def reset(self):
        self.shortest_path_length_calc = self.config.shortest_to_goal_distance
        self.current_path_length = 0
        self.pred_traj_list = [[]]
        self.metrics = {}
        self.sim_step = 0
        self.fail_reason = []
        self.ne = None
        self.stopped = False
        self.prev_position = None

    def _calc_ndtw(self):
        """Ordered DTW with planar Euclidean distance (not graph geodesics)."""
        if not self.pred_traj_list[0]:
            return 0.0
        trajectory = np.asarray(self.pred_traj_list[0])[:, :2]
        reference = np.asarray(self.path_data['reference_path'])[:, :2]
        previous = np.full(len(reference) + 1, np.inf)
        previous[0] = 0.
        for point in trajectory:
            current = np.full_like(previous, np.inf)
            for j, cost in enumerate(np.linalg.norm(reference - point, axis=1), 1):
                current[j] = cost + min(previous[j - 1], previous[j], current[j - 1])
            previous = current
        return float(np.exp(-previous[-1] / (len(reference) * self.success_distance)))

    def update(self, task_obs: dict):  # update related to step
        robot_name = list(task_obs.keys())[0]
        obs = task_obs[robot_name]
        current_position = np.array(obs['globalgps'], copy=True)
        self.fail_reason = obs['fail_reason'] if 'fail_reason' in obs else ''
        self.stopped = obs.get('stopped', False)

        # update step count
        self.sim_step += 1
        # calculate current path_length
        if self.prev_position is not None:  # initialize, warm_up will change position
            self.current_path_length += np.linalg.norm(
                current_position[:2] - self.prev_position[:2]
            )  # total path length, only xy
        else:
            self.pred_traj_list[0].append(current_position)
        self.prev_position = current_position
        # current
        if obs['finish_action']:
            # add trajectory array
            self.pred_traj_list[0].append(
                current_position
            )  # trajectory array, consider calculation to complete trajectory

            # calculate NE, every round needs
            self.ne = np.linalg.norm(current_position[:2] - self.goal_position[:2])

            # OSR check if it has ever been successful
            self.shortest_path_length_calc = min(self.shortest_path_length_calc, self.ne)

    def calc(self):  # last
        self.metrics['shortest_path_length'] = self.shortest_path_length
        # calculate success distance
        self.metrics['NE'] = self.ne
        self.metrics['success'] = float(self.ne < self.success_distance)
        self.metrics['stopped'] = self.stopped

        # OSR check if it has ever been successful
        self.metrics['osr'] = float(self.shortest_path_length_calc < self.success_distance)

        # calculate TL, trajectory total length
        self.metrics['TL'] = self.current_path_length

        # SPL
        denominator = max(self.current_path_length, self.shortest_path_length)
        self.metrics['spl'] = (
            self.metrics['success'] * self.shortest_path_length / denominator
            if denominator
            else self.metrics['success']
        )

        # calculate NDTW
        self.metrics['ndtw_xy'] = self._calc_ndtw()
        self.metrics['ndtw'] = self.metrics['ndtw_xy']
        self.metrics['steps'] = self.sim_step

        self.metrics['episode_id'] = self.path_data['episode_id']  # episode ID
        self.metrics['trajectory_id'] = self.path_data['trajectory_id']  # trajectory ID
        self.metrics['fail_reason'] = self.fail_reason
        self.metrics['reference_path'] = self.path_data['reference_path']
        self.metrics['reference_path'] = np.array(self.metrics['reference_path']).tolist()

        return [self.metrics]
