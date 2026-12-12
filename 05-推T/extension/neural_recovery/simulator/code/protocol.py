"""Frozen success metrics and state restoration rules."""
import gzip
import json
from xml.etree import ElementTree

import numpy as np

from simulation_state import ResetBlock

HOLD_STEPS = 10


def metrics(values, threshold):
    streak = longest = 0
    first = None
    for step, value in enumerate(values, 1):
        streak = streak + 1 if value >= threshold else 0
        longest = max(longest, streak)
        if streak == HOLD_STEPS and first is None:
            first = step
    return {"success": first is not None, "final": streak >= HOLD_STEPS,
            "first_hold_step": first, "longest_hold": longest}


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def compact_xml(xml):
    """Use the arena capacity already verified on the Panda dynamics."""
    root = ElementTree.fromstring(xml)
    size = root.find("size")
    if size is None:
        size = ElementTree.SubElement(root, "size")
    size.attrib.pop("nstack", None)
    size.attrib.pop("njmax", None)
    size.set("memory", "64M")
    return ElementTree.tostring(root, encoding="unicode")


def restore_initial(env, rp, record):
    env.reset_scene(rp.scene_for(record["seed"]))
    expected = record["initial_state"]
    xyz, matrix = env.block_pose()
    for actual, key in ((env.tip_pos(), "tip_xyz"), (xyz, "block_xyz"), (matrix, "block_rotation")):
        np.testing.assert_allclose(actual, expected[key], rtol=0, atol=1e-8)
    assert env.contact_substep_samples == 0


def restore_disturbance(env, rp, archived):
    event = archived["reset"]
    step = event["after_step"]
    prefix = archived["actual"][:step]
    env.reset_scene(rp.scene_for(archived["seed"]))
    for sample in prefix:
        env.execute_xy(sample["target_xy"])
    np.testing.assert_allclose(env.tip_pos(), prefix[-1]["tip_xyz"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(env.block_pose()[0], event["block_before"], atol=1e-8, rtol=0)
    reset = ResetBlock(tuple(event["block_after"]), tuple(map(tuple, event["rotation_after"])),
                       tuple(event["offset_xy"]), step)
    applied = reset.apply(env, prefix[-1])
    np.testing.assert_allclose(applied["coverage_after"], event["coverage_after"], atol=1e-8, rtol=0)


def restore_mid_reset(env, rp, row):
    env.reset_scene(rp.scene_for(row["seed"]))
    position, rotation = env.block_pose()
    event = row["reset"]
    step = event["after_step"]
    prefix = row["actual"][:step]
    for action in prefix:
        env.execute_xy(action["target_xy"])
    for actual, expected in ((env.tip_pos(), prefix[-1]["tip_xyz"]),
                             (env.block_pose()[0], event["block_before"])):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
    placed = ResetBlock(tuple(position), tuple(map(tuple, rotation)),
                        tuple(event["offset_xy"]), step).apply(env, prefix[-1])
    for key in ("block_after", "rotation_after", "coverage_after"):
        np.testing.assert_allclose(placed[key], event[key], rtol=0, atol=1e-8)
