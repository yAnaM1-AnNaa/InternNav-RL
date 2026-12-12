"""Read frozen IROS patch-risk calibration and combine two inference scores."""

import json
import re
from pathlib import Path

import numpy as np


CALIBRATION_MODE = 'current_plus_history'
CALIBRATION_TOLERANCE_M = 0.2
TARGET_GROUND_FALSE_BLOCK_RATE = 0.05
FUSION_METHOD = 'geometric_mean_upper_tail'
CHECKPOINT_ARMS = ('student', 'direct_stepp')
CALIBRATION_ARMS = ('teacher', *CHECKPOINT_ARMS, 'fused')


def _upper_tail(scores, ground_sorted):
    ground = np.asarray(ground_sorted, dtype=np.float64)
    if ground.ndim != 1 or not len(ground):
        raise ValueError('Expected a nonempty sorted ground score distribution')
    below = np.searchsorted(ground, np.asarray(scores, dtype=np.float64), side='left')
    return (1 + len(ground) - below) / (1 + len(ground))


def fusion_score(student_scores, direct_scores, student_ground_sorted, direct_ground_sorted):
    """Combine equally shaped scores using the two sorted development ground arrays."""
    if np.shape(student_scores) != np.shape(direct_scores):
        raise ValueError('Student and direct STEPP scores must have the same shape')
    student_p = _upper_tail(student_scores, student_ground_sorted)
    direct_p = _upper_tail(direct_scores, direct_ground_sorted)
    return 1.0 - np.sqrt(student_p * direct_p)


def load_risk_calibration(path):
    """Read and validate the versioned calibration JSON used by inference and evaluation."""
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(payload, dict) or payload.get('schema_version') != 1
            or payload.get('decision_operator') != '>'
            or payload.get('stratum') != {'mode': CALIBRATION_MODE, 'tolerance_m': CALIBRATION_TOLERANCE_M}
            or payload.get('target_ground_false_block_rate') != TARGET_GROUND_FALSE_BLOCK_RATE):
        raise ValueError(f'Unsupported IROS risk calibration schema at {path}')

    scenes = payload.get('development_scenes')
    if (not isinstance(scenes, list) or not scenes
            or any(not isinstance(scene, str) or not re.fullmatch(r'[A-Za-z0-9_]+', scene) for scene in scenes)
            or len(scenes) != len(set(scenes))):
        raise ValueError(f'Expected distinct development scene IDs in risk calibration at {path}')
    checkpoints = payload.get('checkpoint_sha256')
    if (not isinstance(checkpoints, dict) or set(checkpoints) != set(CHECKPOINT_ARMS)
            or any(not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value)
                   for value in checkpoints.values())):
        raise ValueError(f'Expected SHA-256 digests for both risk checkpoints at {path}')
    thresholds = payload.get('thresholds')
    if (not isinstance(thresholds, dict) or set(thresholds) != set(CALIBRATION_ARMS)
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in thresholds.values())):
        raise ValueError(f'Expected four normalized risk thresholds at {path}')

    fusion = payload.get('fusion')
    count = payload.get('development_ground_patches')
    if not isinstance(fusion, dict) or fusion.get('method') != FUSION_METHOD or type(count) is not int or count <= 0:
        raise ValueError(f'Expected the fitted development ground distributions at {path}')
    for name in CHECKPOINT_ARMS:
        values = fusion.get(f'{name}_ground_sorted')
        if (not isinstance(values, list) or len(values) != count
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values)
                or any(second < first for first, second in zip(values, values[1:]))):
            raise ValueError(f'Expected {count} sorted normalized {name} development ground scores at {path}')
    return payload
