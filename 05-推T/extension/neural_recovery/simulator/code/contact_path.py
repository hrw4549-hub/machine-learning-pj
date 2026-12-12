"""Plan planar paths to candidate contact points without changing simulator state."""
from __future__ import annotations

from heapq import heappop, heappush

import numpy as np

CLEARANCE = .015
STAGING = .017
WAYPOINT_SPACING = .021
BRANCH_STEPS = 32
WINDOW = 10
MAX_APPROACH = 16
MAX_TRAVEL = .25
BRANCHES = 6
PENETRATIONS = (.003, .007)

# Outline in the same object frame as the collision boxes.
RIM = np.array([[-60, 0], [60, 0], [60, -30], [15, -30], [15, -120],
                [-15, -120], [-15, -30], [-60, -30]], dtype=float)
BOXES = np.array([[[0, -15], [60, 15]], [[0, -75], [15, 45]]], dtype=float)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def clearance(points, boxes):
    d = np.abs(points[..., None, :] - boxes[:, 0]) - boxes[:, 1]
    signed = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)
    return signed.min(axis=-1)


def segment_points(a, b, spacing):
    count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
    return np.linspace(a, b, count + 1)[1:]


def approach_paths(tip, starts, boxes):
    # Rectangle corners inflated by the pusher radius plus a buffer are waypoints
    # around the T; a graph edge must keep the complete straight segment clear.
    corner_signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    corners = (boxes[:, None, 0] + corner_signs * (boxes[:, None, 1] + .019)).reshape(-1, 2)
    corners = corners[clearance(corners, boxes) >= CLEARANCE]
    nodes = np.vstack((tip, corners, starts))
    count_base = 1 + len(corners)
    start_clearance = float(clearance(tip, boxes))
    edges = {i: [] for i in range(len(nodes))}
    for i in range(count_base):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            samples = segment_points(a, b, .0015)
            margins = clearance(samples, boxes)
            if i == 0 and start_clearance < CLEARANCE:
                # A tip already touching may back away from its current edge.
                if margins[-1] < CLEARANCE or np.any(margins < start_clearance - .0005):
                    continue
                secured = np.flatnonzero(margins >= CLEARANCE)[0]
                if np.any(margins[secured:] < CLEARANCE):
                    continue
            elif np.any(margins < CLEARANCE):
                continue
            length = float(np.linalg.norm(b - a))
            edges[i].append((length, j))
            if j < count_base:
                edges[j].append((length, i))
    queue = [(0., 0, ())]
    routes = {}
    while queue:
        cost, node, prefix = heappop(queue)
        if node in routes or cost > MAX_TRAVEL:
            continue
        prefix = (*prefix, node)
        routes[node] = cost, prefix
        for length, neighbour in edges[node]:
            if neighbour not in routes:
                heappush(queue, (cost + length, neighbour, prefix))
    return [(index, distance, nodes[list(path)]) for node, (distance, path) in routes.items()
            if (index := node - count_base) >= 0]


def candidates(rp, xy, yaw, tip, coverage_now, *, penetrations=PENETRATIONS, rank=None):
    basis = rotation(yaw)
    local_tip = (tip - xy) @ basis
    boxes = BOXES * rp.SCALE
    outline = RIM * rp.SCALE
    contacts, normals, labels = [], [], []
    for edge, a in enumerate(outline):
        b = outline[(edge + 1) % len(outline)]
        tangent = (b - a) / np.linalg.norm(b - a)
        inward = np.array([tangent[1], -tangent[0]])
        for fraction in (.22, .50, .78):
            contacts.append(a + fraction * (b - a))
            normals.append(inward)
            labels.append((edge, fraction))
    contacts, normals = np.array(contacts), np.array(normals)
    starts = contacts - STAGING * normals
    goal = rp.tee_pieces(rp.CENTER, rotation(rp.GOAL_YAW))
    variants = []
    for index, distance, path in approach_paths(local_tip, starts, boxes):
        waypoints = np.concatenate([segment_points(a, b, WAYPOINT_SPACING)
                                    for a, b in zip(path[:-1], path[1:])])
        if len(waypoints) > MAX_APPROACH:
            continue
        edge, fraction = labels[index]
        contact, inward = contacts[index], normals[index]
        world_inward = inward @ basis.T
        moment = float(np.linalg.det(np.stack([contact - np.array([0, -40.7142857]) * rp.SCALE,
                                               inward])))
        if np.any(np.abs(waypoints @ basis.T + xy - rp.CENTER) > .222):
            continue
        for depth in penetrations:
            end = starts[index] + (.004 + depth) * inward
            end_world = end @ basis.T + xy
            if np.any(np.abs(end_world - rp.CENTER) > .222):
                continue
            # Rough planar model is used only to order which commands to test.
            # The observed coverage in MuJoCo determines the label.
            shift = depth * world_inward
            spin = np.clip(depth * moment / .002, -.12, .12)
            projected_xy = xy + shift - (rotation(yaw + spin) - basis) @ (np.array([0, -40.7142857]) * rp.SCALE)
            projected_overlap = rp.measured_coverage(rp.tee_pieces(projected_xy, rotation(yaw + spin)), goal)
            priority = (projected_overlap - coverage_now - .04 * distance if rank is None
                        else rank(projected_xy, yaw + spin, distance))
            variants.append({"edge": edge, "fraction": fraction, "push_m": depth,
                             "approach_m": distance, "priority": priority,
                             "projected_overlap": projected_overlap, "waypoints": (waypoints @ basis.T + xy).tolist(),
                             "end_xy": end_world.tolist(), "direction": world_inward.tolist(),
                             "contact_local": contact.tolist(), "moment_arm_m": moment})
    variants.sort(key=lambda row: (-row["priority"], row["edge"], row["fraction"], row["push_m"]))
    # Give distinct edges a chance before spending more trials on the same one.
    first, remaining, seen = [], [], set()
    for variant in variants:
        (remaining if variant["edge"] in seen else first).append(variant)
        seen.add(variant["edge"])
    return (first[:4] + remaining[:2] + first[4:])[:BRANCHES]

