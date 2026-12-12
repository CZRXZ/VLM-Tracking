import numpy as np

from vlm_tracking.perception.identity import IdentityGate, costs, describe


def _scene(slots):
    height, width = 110, 160
    rgb = np.full((height, width, 3), [150, 145, 141], dtype=np.uint8)
    regions = []
    for x, y, size_x, size_y, color in slots:
        region = np.zeros((height, width), dtype=bool)
        region[y:y+size_y, x:x+size_x] = True
        rgb[region] = color
        regions.append(region)
    return rgb, regions


def test_color_evidence_does_not_depend_on_position_and_scale():
    rgb, masks = _scene([(9, 10, 46, 42, [123, 36, 76])])
    reference = describe(rgb, masks[0])
    rgb, masks = _scene([(78, 16, 58, 53, [138, 46, 87])])
    compare = describe(rgb, masks[0])
    assert costs(reference, compare)[0] < 0.1
    assert not reference.quantiles.flags.writeable and not reference.pattern.flags.writeable


def test_initial_negative_excludes_equal_appearance():
    rgb, masks = _scene([(9, 11, 44, 42, [123, 36, 76]), (78, 10, 44, 42, [123, 36, 76])])
    gate = IdentityGate(rgb, masks[0], masks)
    rgb, masks = _scene([(83, 10, 44, 42, [123, 36, 76])])
    result = gate.assess(rgb, masks)
    assert not result.allowed
    assert result.reason == "identity_known_distractor"


def test_unknown_equal_appearance_is_ambiguous_in_same_observation():
    rgb, masks = _scene([(9, 11, 44, 42, [123, 36, 76])])
    gate = IdentityGate(rgb, masks[0], masks)
    rgb, masks = _scene([(83, 10, 44, 42, [123, 36, 76]), (22, 11, 44, 42, [123, 36, 76])])
    result = gate.assess(rgb, masks)
    assert not result.allowed
    assert result.reason == "identity_ambiguous"


def test_recovery_requires_contiguous_evidence_and_motion_continuity():
    rgb, masks = _scene([(5, 5, 35, 35, [123, 36, 76]), (105, 15, 35, 35, [123, 36, 76])])
    gate = IdentityGate(rgb, masks[0], [masks[0]])
    left, right = [describe(rgb, m) for m in masks]
    assert not gate.observe_recovery(left)
    assert not gate.observe_recovery(None)
    assert not gate.observe_recovery(left)
    assert not gate.observe_recovery(right)
    assert gate.observe_recovery(right)
