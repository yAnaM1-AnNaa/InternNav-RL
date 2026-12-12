"""Join FGR2R sub-instructions to original R2R and IROS VLN-PE routes.

FGR2R's author release stores tokenized clauses and human-annotated sub-paths.
The output is offline supervision. The input to a policy can use a separately
written destination and observations available at the current decision step.
"""

import ast
import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


Position = tuple[float, float, float]
MatchStatus = Literal['matched', 'route_only', 'unmatched', 'ambiguous', 'conflict']
ReferenceStatus = Literal['unavailable', 'unverified', 'verified', 'mismatch']


@dataclass(frozen=True)
class Clause:
    """A tokenized FGR2R clause with zero-based, inclusive route boundaries."""

    tokens: tuple[str, ...]
    start_index: int
    end_index: int
    start_viewpoint: str
    end_viewpoint: str


@dataclass(frozen=True)
class Alignment:
    """Independent evidence for the language join and reference-path indices.

    Clause indices always refer to ``viewpoints``. With ``reference_status``
    equal to ``verified``, the same indices address the episode's reference
    path. They never index a robot's control steps or video frames.
    """

    status: MatchStatus
    reason: str
    scan: str
    path_id: int | None = None
    viewpoints: tuple[str, ...] = ()
    instruction_index: int | None = None
    clauses: tuple[Clause, ...] = ()
    reference_status: ReferenceStatus = 'unavailable'
    max_horizontal_error_m: float | None = None
    max_vertical_error_m: float | None = None

    @property
    def reliable(self) -> bool:
        """Whether the instruction has a unique, valid FGR2R sub-path annotation."""
        return self.status == 'matched'


@dataclass(frozen=True)
class _Route:
    scan: str
    path_id: int
    viewpoints: tuple[str, ...]
    instructions: tuple[str, ...]
    annotations: tuple[tuple[Clause, ...] | None, ...]


def _normalize_instruction(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def _scene_id(value: str) -> str:
    return value.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1].removesuffix('.glb')


def _path_id(value: int | str) -> int:
    if type(value) is int or isinstance(value, str) and re.fullmatch(r'[0-9]+', value):
        return int(value)
    raise ValueError(f'Expected an R2R path ID, got {value!r}')


def _parse_clauses(tokens, bounds, path: tuple[str, ...]) -> tuple[Clause, ...] | None:
    if not isinstance(tokens, list) or not isinstance(bounds, list) or not tokens or len(tokens) != len(bounds):
        return None

    clauses = []
    previous_end = 1
    for words, boundary in zip(tokens, bounds):
        if not isinstance(words, list) or not words or not all(isinstance(word, str) and word for word in words):
            return None
        if not isinstance(boundary, list) or len(boundary) != 2 or any(type(index) is not int for index in boundary):
            return None
        start, end = boundary
        if start != previous_end or not 1 <= start <= end <= len(path):
            return None
        clauses.append(Clause(tuple(words), start - 1, end - 1, path[start - 1], path[end - 1]))
        previous_end = end
    return tuple(clauses) if previous_end == len(path) else None


def _parse_route(row: Mapping) -> _Route:
    scan = row['scan']
    if not isinstance(scan, str) or not scan:
        raise ValueError('FGR2R scan must be a nonempty string')
    path = _viewpoint_path(row['path'])
    instructions = row['instructions']
    if not isinstance(instructions, list) or not all(isinstance(item, str) and item.strip() for item in instructions):
        raise ValueError('FGR2R instructions must be a list of nonempty strings')

    chunk_words = row.get('new_instructions')
    if isinstance(chunk_words, str):
        try:
            chunk_words = ast.literal_eval(chunk_words)
        except (SyntaxError, ValueError):
            chunk_words = None
    chunk_views = row.get('chunk_view')
    annotations = [None] * len(instructions)
    if isinstance(chunk_words, list) and isinstance(chunk_views, list) and len(chunk_words) == len(chunk_views):
        # Fourteen training routes append a fourth R2R instruction without a fourth sub-path.
        if len(chunk_words) == len(instructions) or (len(chunk_words), len(instructions)) == (3, 4):
            for index, (words, bounds) in enumerate(zip(chunk_words, chunk_views)):
                annotations[index] = _parse_clauses(words, bounds, path)

    return _Route(
        scan, _path_id(row['path_id']), path, tuple(map(_normalize_instruction, instructions)), tuple(annotations)
    )


def _viewpoint_path(values: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not values or not all(isinstance(v, str) and v for v in values):
        raise ValueError('Expected a nonempty sequence of viewpoint IDs')
    return tuple(values)


def _valid_position(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(component) in (int, float) and math.isfinite(component) for component in value)
    )


def load_matterport_viewpoints(directory: str | Path) -> dict[tuple[str, str], Position]:
    """Read Matterport connectivity positions as approximate Habitat floor coordinates.

    The Matterport pose translation is (x, y, z) with Z up. Habitat uses
    (x, z, -y) with Y up. Subtract the graph's viewpoint height from the
    vertical coordinate before comparing with the agent's reference path.
    """
    positions = {}
    for file in Path(directory).glob('*_connectivity.json'):
        scan = file.stem.removesuffix('_connectivity')
        with file.open(encoding='utf-8') as stream:
            for node in json.load(stream):
                if node['included']:
                    pose = node['pose']
                    positions[scan, node['image_id']] = (pose[3], pose[11] - node['height'], -pose[7])
    return positions


class FGR2RIndex:
    """Index one or more author splits by scan and original R2R path identity."""

    def __init__(
        self,
        records: Sequence[Mapping],
        *,
        viewpoint_positions: Mapping[tuple[str, str], Position] | None = None,
        horizontal_tolerance_m: float = 0.10,
        vertical_tolerance_m: float = 0.50,
    ):
        if not all(
            math.isfinite(tolerance) and tolerance > 0 for tolerance in (horizontal_tolerance_m, vertical_tolerance_m)
        ):
            raise ValueError('Reference position tolerances must be positive and finite')
        self._positions = viewpoint_positions if viewpoint_positions is not None else {}
        self._horizontal_tolerance = horizontal_tolerance_m
        self._vertical_tolerance = vertical_tolerance_m
        self._routes = [_parse_route(record) for record in records]
        self._by_id = defaultdict(set)
        self._by_path = defaultdict(set)
        for index, route in enumerate(self._routes):
            self._by_id[route.scan, route.path_id].add(index)
            self._by_path[route.scan, route.viewpoints].add(index)

    @classmethod
    def from_json(cls, *files: str | Path, **kwargs):
        records = []
        for file in files:
            with Path(file).open(encoding='utf-8') as stream:
                records.extend(json.load(stream))
        return cls(records, **kwargs)

    def align_episode(self, episode: Mapping) -> Alignment:
        """Read the IROS VLN-PE episode format or a flattened R2R record."""
        instruction = episode.get('instruction')
        if isinstance(instruction, Mapping):
            instruction = instruction.get('instruction_text')
        return self.align(
            episode.get('scene_id', episode.get('scan')),
            instruction=instruction,
            path_id=episode.get('trajectory_id', episode.get('path_id')),
            viewpoint_path=episode.get('viewpoint_path', episode.get('path')),
            reference_path=episode.get('reference_path'),
        )

    def align(
        self,
        scene: str | None,
        *,
        instruction: str | None = None,
        path_id: int | str | None = None,
        viewpoint_path: Sequence[str] | None = None,
        reference_path: Sequence[Sequence[float]] | None = None,
    ) -> Alignment:
        """Require scan and path identity, then match the full original instruction."""
        scan = _scene_id(scene) if isinstance(scene, str) else ''
        if not scan or (path_id is None and viewpoint_path is None):
            return Alignment('unmatched', 'missing_scene_or_route', scan)

        evidence = []
        if path_id is not None:
            evidence.append(self._by_id.get((scan, _path_id(path_id)), set()))
        if viewpoint_path is not None:
            evidence.append(self._by_path.get((scan, _viewpoint_path(viewpoint_path)), set()))
        candidates = set.intersection(*evidence)
        if not candidates:
            if any(evidence):
                return Alignment('conflict', 'route_evidence_disagrees', scan)
            return Alignment('unmatched', 'unknown_route', scan)

        normalized = _normalize_instruction(instruction) if isinstance(instruction, str) else ''
        matches = [
            (route_index, instruction_index)
            for route_index in candidates
            for instruction_index, candidate in enumerate(self._routes[route_index].instructions)
            if normalized == candidate
        ]
        if len(matches) > 1 or (not matches and len(candidates) > 1):
            return Alignment('ambiguous', 'multiple_instruction_matches' if matches else 'multiple_routes', scan)

        instruction_index = None
        clauses = ()
        if matches:
            route_index, instruction_index = matches[0]
            route = self._routes[route_index]
            clauses = route.annotations[instruction_index] or ()
            reason = 'original_instruction' if clauses else 'annotation_missing_or_invalid'
        else:
            route = self._routes[next(iter(candidates))]
            reason = 'instruction_changed' if normalized else 'instruction_missing'

        reference_status, horizontal_error, vertical_error = self._verify_reference(route, reference_path)
        return Alignment(
            status='matched' if clauses else 'route_only',
            reason=reason,
            scan=scan,
            path_id=route.path_id,
            viewpoints=route.viewpoints,
            instruction_index=instruction_index,
            clauses=clauses,
            reference_status=reference_status,
            max_horizontal_error_m=horizontal_error,
            max_vertical_error_m=vertical_error,
        )

    def _verify_reference(
        self,
        route: _Route,
        reference_path: Sequence[Sequence[float]] | None,
    ) -> tuple[ReferenceStatus, float | None, float | None]:
        if reference_path is None:
            return 'unavailable', None, None
        if len(reference_path) != len(route.viewpoints) or not all(map(_valid_position, reference_path)):
            return 'mismatch', None, None
        expected = [self._positions.get((route.scan, viewpoint)) for viewpoint in route.viewpoints]
        if not all(map(_valid_position, expected)):
            return 'unverified', None, None

        horizontal_error = vertical_error = 0.0
        for observed, position in zip(reference_path, expected):
            horizontal_error = max(horizontal_error, math.hypot(observed[0] - position[0], observed[2] - position[2]))
            vertical_error = max(vertical_error, abs(observed[1] - position[1]))
        if horizontal_error > self._horizontal_tolerance or vertical_error > self._vertical_tolerance:
            return 'mismatch', horizontal_error, vertical_error
        return 'verified', horizontal_error, vertical_error
