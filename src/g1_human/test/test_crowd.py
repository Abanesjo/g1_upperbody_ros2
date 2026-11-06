import jax
import numpy as np
import pytest

from g1_cbf.jax_kinematics import (
    CONTROLLED_JOINTS,
    LEG_JOINTS,
    capsule_endpoints_all,
)
from g1_human.crowd import (
    KNEE_SWING,
    LEG_LEAN,
    STANDING_LEG_POSE,
    STANDING_POSE,
    CrowdSimulator,
    step_frequency,
)
from g1_human.human_body import (
    HUMAN_CAPSULE_NAMES,
    PELVIS_HEIGHT,
    STANDING_KNEE_ANGLE,
    human_capsules,
)

CENTER = np.array([1.0, -2.0])
DT = 1.0 / 30.0


def _crowd(seed=0, **kwargs):
    params = {'num_humans': 30, 'side_length': 10.0, 'center': CENTER}
    params.update(kwargs)
    return CrowdSimulator(rng=np.random.default_rng(seed), **params)


def test_nobody_starts_near_the_centre_and_everybody_stays_in_the_square():
    crowd = _crowd(spawn_keepout_radius=2.0)
    assert (np.linalg.norm(crowd.position - CENTER, axis=1) >= 2.0).all()

    for _ in range(3000):  # 100 s
        crowd.step(DT)
        assert (np.abs(crowd.position - CENTER) <= 5.0 + 1e-9).all()


def test_humans_walk_between_waypoints_within_their_speed_range():
    crowd = _crowd()
    start = crowd.position.copy()
    first_waypoints = crowd.waypoint.copy()
    speeds = []
    for _ in range(900):  # 30 s
        crowd.step(DT)
        speeds.append(crowd.speed.copy())

    speeds = np.array(speeds)
    assert speeds.min() >= 0.0
    assert speeds.max() <= 1.2 + 1e-9
    assert np.mean(np.linalg.norm(crowd.position - start, axis=1) > 0.5) > 0.9
    # Most have reached their first waypoint and picked another.
    assert np.mean((crowd.waypoint != first_waypoints).any(axis=1)) > 0.9


def test_the_seed_fixes_the_crowd():
    a, b = _crowd(seed=3), _crowd(seed=3)
    for _ in range(100):
        a.step(DT)
        b.step(DT)

    np.testing.assert_array_equal(a.position, b.position)
    assert not np.array_equal(
        _crowd(seed=3).position, _crowd(seed=4).position,
    )


def test_a_standing_human_holds_the_standing_pose():
    crowd = _crowd(num_humans=2)
    crowd.speed[:] = 0.0

    q, q_legs, knees, pelvis_height = crowd.walking_pose()

    np.testing.assert_allclose(q, np.tile(STANDING_POSE, (2, 1)))
    np.testing.assert_allclose(q_legs, np.tile(STANDING_LEG_POSE, (2, 1)))
    np.testing.assert_allclose(knees, STANDING_KNEE_ANGLE)
    np.testing.assert_allclose(pelvis_height, PELVIS_HEIGHT)


def test_walking_swings_the_legs_in_antiphase_and_each_arm_against_its_leg():
    crowd = _crowd(num_humans=1)
    crowd.speed[:] = 1.0
    hips = (LEG_JOINTS.index('left_hip_pitch_joint'),
            LEG_JOINTS.index('right_hip_pitch_joint'))
    shoulders = (CONTROLLED_JOINTS.index('left_shoulder_pitch_joint'),
                 CONTROLLED_JOINTS.index('right_shoulder_pitch_joint'))

    swings = 0
    for phase in np.linspace(0.1, 2.0 * np.pi, 12, endpoint=False):
        crowd.phase[:] = phase
        q, q_legs, _, _ = crowd.walking_pose()
        # Positive pitch is backward for both joints.
        legs = q_legs[0, list(hips)] - LEG_LEAN
        assert legs[0] * legs[1] < 0.0
        for leg, shoulder in zip(legs, shoulders):
            arm = q[0, shoulder] - STANDING_POSE[shoulder]
            assert arm * leg <= 0.0
            swings += abs(arm) > 0.05
    assert swings > 12


def test_the_knee_bends_most_in_mid_swing():
    crowd = _crowd(num_humans=1)
    crowd.speed[:] = 1.0  # the reference step
    crowd.phase[:] = 1.5 * np.pi  # left leg in mid-swing, right in stance

    _, _, knees, _ = crowd.walking_pose()

    assert knees[0, 0] == pytest.approx(STANDING_KNEE_ANGLE + KNEE_SWING)
    assert knees[0, 1] == pytest.approx(STANDING_KNEE_ANGLE)


def test_slow_walkers_still_step_about_once_a_second():
    crowd = _crowd(num_humans=1)
    crowd.speed[:] = 0.1
    crowd.phase[:] = 0.0
    crowd.pause_left[:] = 0.0
    crowd.target_speed[:] = 0.1
    crowd.waypoint[:] = crowd.position + [[4.0, 0.0]]
    crowd.heading[:] = 0.0

    for _ in range(30):  # 1 s
        crowd.step(DT)

    # More than one step (half a cycle) in a second.
    assert crowd.phase[0] > np.pi


_FK = jax.jit(capsule_endpoints_all)
_SHINS = [HUMAN_CAPSULE_NAMES.index('left_shin'),
          HUMAN_CAPSULE_NAMES.index('right_shin')]


def _shin_ends_world(crowd):
    """World positions (2, 3) of the left and right shin ends of human 0."""
    q, q_legs, knees, pelvis_height = crowd.walking_pose()
    a, b = _FK(q[0], q_legs[0])
    _, b, _, _ = human_capsules(np.asarray(a), np.asarray(b), knees[0])
    c, s = np.cos(crowd.heading[0]), np.sin(crowd.heading[0])
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    offset = np.append(crowd.position[0], pelvis_height[0])
    return b[_SHINS] @ rotation.T + offset


@pytest.mark.parametrize('speed', [0.1, 0.25, 0.5, 1.0])
def test_the_stance_foot_stays_planted(speed):
    heading = 0.3
    crowd = CrowdSimulator(
        1, 100.0, (0.0, 0.0), min_speed=speed, max_speed=speed,
        rng=np.random.default_rng(0),
    )
    crowd.position[:] = 0.0
    crowd.heading[:] = heading
    crowd.speed[:] = speed
    crowd.pause_left[:] = 0.0
    crowd.waypoint[:] = 40.0 * np.array([[np.cos(heading), np.sin(heading)]])
    crowd.phase[:] = 0.1
    floor = _shin_ends_world(_crowd(num_humans=1))[0, 2]  # standing

    footprints = []
    open_prints = [None, None]  # the footprint each foot is making
    for _ in range(int(3.0 / step_frequency(speed) / DT)):  # three steps
        crowd.step(DT)
        cycle = (crowd.phase[0] / (2.0 * np.pi) + np.array([0.0, 0.5])) % 1.0
        ends = _shin_ends_world(crowd)
        for side in (0, 1):
            if cycle[side] >= 0.5:
                # The swing foot stays off the floor.
                assert ends[side, 2] >= floor - 1e-6
                open_prints[side] = None
                continue
            # The stance foot neither sinks nor floats.
            assert ends[side, 2] == pytest.approx(floor, abs=1e-6)
            if open_prints[side] is None:
                open_prints[side] = []
                footprints.append(open_prints[side])
            open_prints[side].append(ends[side, :2])

    assert len(footprints) >= 3
    for footprint in footprints:
        slide = np.ptp(np.array(footprint), axis=0)
        assert np.all(slide < 1e-6), slide


@pytest.mark.parametrize('kwargs', [
    {'num_humans': 0},
    {'side_length': 0.0},
    {'min_speed': 1.5},
    {'spawn_keepout_radius': 5.0},
])
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        _crowd(**kwargs)
