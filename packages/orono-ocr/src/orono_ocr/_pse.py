"""Progressive scale expansion with the reference's FIFO tie-breaking."""

import cv2
import numpy as np

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def expand_labels(kernels: np.ndarray, min_area: int) -> tuple[np.ndarray, int]:
    count, labels = cv2.connectedComponents(kernels[-1], connectivity=4)
    flat = labels.ravel()
    small = np.bincount(flat, minlength=count) < min_area
    small[0] = False
    flat[small[flat]] = 0

    height, width = labels.shape
    for kernel in kernels[-2::-1]:
        mask = kernel.ravel()
        # Only seeds bordering an eligible pixel can add anything to the queue.
        eligible = (labels == 0) & (kernel != 0)
        boundary = cv2.dilate(eligible.view(np.uint8), _CROSS)
        frontier = np.flatnonzero((labels != 0) & boundary)
        while frontier.size:
            # Keep the native queue's raster seed order and up/down/left/right
            # neighbor order. At each depth the first parent to claim a pixel wins.
            y, x = np.divmod(frontier, width)
            neighbors = frontier[:, None] + [-width, width, -1, 1]
            inside = np.column_stack((y > 0, y < height - 1, x > 0, x < width - 1))
            parents, steps = np.nonzero(inside)
            targets = neighbors[parents, steps]
            available = (flat[targets] == 0) & (mask[targets] != 0)
            targets = targets[available]
            parents = parents[available]
            _, first = np.unique(targets, return_index=True)
            first.sort()
            flat[targets[first]] = flat[frontier[parents[first]]]
            frontier = targets[first]
    return labels, count


def polygons(kernels: np.ndarray, probabilities: np.ndarray, min_area: int, min_score: float):
    rows = np.flatnonzero(kernels[0].any(axis=1))
    if not rows.size:
        return
    cols = np.flatnonzero(kernels[0].any(axis=0))
    height, width = rows[-1] + 1, cols[-1] + 1
    labels, count = expand_labels(kernels[:, :height, :width], min_area)

    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    top = np.full(count, height)
    left = np.full(count, width)
    bottom = np.zeros(count, dtype=np.intp)
    right = np.zeros(count, dtype=np.intp)
    np.minimum.at(top, ids, ys)
    np.minimum.at(left, ids, xs)
    np.maximum.at(bottom, ids, ys + 1)
    np.maximum.at(right, ids, xs + 1)

    for idx in np.flatnonzero(bottom):
        sl = (slice(top[idx], bottom[idx]), slice(left[idx], right[idx]))
        region = labels[sl] == idx
        score = float(probabilities[sl][region].mean())
        if score < min_score:
            continue
        contours, _ = cv2.findContours(region.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(points) < 3:
            continue
        points = (points + [left[idx], top[idx]]).astype(np.float32)
        polygon = cv2.approxPolyDP(points, .002 * cv2.arcLength(points, True), True).reshape(-1, 2)
        if len(polygon) >= 3:
            yield polygon, score
