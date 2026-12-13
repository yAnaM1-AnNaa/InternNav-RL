"""Audit actual S2 inputs in direct-policy logs, counting ordinary and tilted captures separately."""
import re


def inspect_history(row, limit, *, bounded=True):
    """Map frame IDs back to decision indices. The first pixel prediction pins its own image."""
    if not 1 <= limit <= 32:
        raise ValueError('Invalid visual budget')
    indices, down, checked = {}, set(), []
    anchor = None
    for e in row['events']:
        i = e['index']
        current = len(indices)
        indices[current] = i
        queries = e['info'].get('queries', [])
        if not queries:
            continue
        if len(queries) != 1:
            raise ValueError('Expected one direct S2 query per decision')
        q = queries[0]
        frames = q['frames']
        if not frames or frames[-1] != current or frames != sorted(set(frames)):
            raise ValueError('Unordered history or missing current image')
        history = frames[:-1]
        if any(k not in indices or (k in down and k != anchor) for k in history):
            raise ValueError('Extraneous or unknown frame')
        if anchor is not None and anchor not in history:
            raise ValueError('Missing first waypoint anchor')
        available = i + int(not bounded and anchor in down)
        if bounded and anchor is not None:
            # The pinned normal/tilted image plus all subsequent normal captures.
            available = i - indices[anchor]
            if history[0] != anchor:
                raise ValueError('Pre-anchor observations in bounded mode')
        if len(history) != min(available, limit):
            raise ValueError(f'Expected {min(available, limit)} past images, observed {len(history)}')
        checked.append(dict(index=i, current=current, anchor=anchor, frames=history,
                            past=[indices[k] for k in history]))
        replies = [q['reply'], *q.get('down_replies', [])]
        for j, text in enumerate(replies):
            if j:
                if replies[j-1] != '↓':
                    raise ValueError('Unexpected downward image')
                indices[current+j] = i
                down.add(current+j)
            if anchor is None and re.fullmatch(r'\d+\s+\d+', text):
                anchor = current+j
    return checked
