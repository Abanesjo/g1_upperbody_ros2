import copy
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cbfpy import CBFConfig

from g1_cbf.active_pairs import EXTERNAL_ROBOT_BODY_INDICES
from g1_cbf.cbf_config import G1CollisionCBFConfig
from g1_cbf.jax_kinematics import (
    BODY_INDEX,
    COLLISION_PAIR_INDICES,
    CONTROLLED_JOINT_DEFAULTS,
    N_CONTROLLED_JOINTS,
    N_HUMAN_CAPSULES,
    N_LEG_JOINTS,
    N_SELF_PAIRS,
    RADII,
    TORSO_BODY_INDEX,
    capsule_endpoints_all,
    compute_human_sphere_counts,
)


PAIR_SLOTS = 12
# One human's capsules, as in config/params.yaml.
HUMAN_HALF_LENGTHS = [
    0.33, 0.20, 0.20, 0.145, 0.145, 0.225, 0.225, 0.16, 0.16, 0.225, 0.225,
]
HUMAN_RADII = [
    0.10, 0.05, 0.05, 0.05, 0.05, 0.065, 0.065, 0.10, 0.10, 0.065, 0.065,
]


def _scenario(seed):
    rng = np.random.default_rng(seed)
    z = jnp.array(
        CONTROLLED_JOINT_DEFAULTS
        + rng.uniform(-0.3, 0.3, CONTROLLED_JOINT_DEFAULTS.shape)
    )
    q_legs = jnp.array(rng.uniform(-0.2, 0.2, N_LEG_JOINTS))
    centers = rng.uniform(
        [-0.2, -0.8, -0.4], [1.0, 0.8, 0.6], (N_HUMAN_CAPSULES, 3),
    )
    half_axes = rng.uniform(-0.15, 0.15, (N_HUMAN_CAPSULES, 3))
    human_capsules = jnp.array(np.column_stack([
        centers + half_axes,
        centers - half_axes,
        rng.uniform(0.05, 0.1, N_HUMAN_CAPSULES),
    ]))
    robot_bodies = rng.choice(
        np.array(EXTERNAL_ROBOT_BODY_INDICES), PAIR_SLOTS,
    )
    # The torso pair uses external_torso_margin_phi instead.
    robot_bodies[0] = TORSO_BODY_INDEX
    pair_indices = np.column_stack([
        robot_bodies, rng.integers(0, N_HUMAN_CAPSULES, PAIR_SLOTS),
    ]).astype(np.int32)
    pair_mask = rng.random(PAIR_SLOTS) < 0.7
    pair_mask[:2] = [True, False]
    return z, q_legs, human_capsules, pair_indices, pair_mask


def _per_pair_barriers(config, z, q_legs, human_capsules, pair_indices,
                       pair_mask):
    """Self-collision and external barriers, one pair at a time."""
    a, b = capsule_endpoints_all(z, q_legs)
    barriers = [
        config._capsule_barrier(
            RADII[i], a[i], b[i], RADII[j], a[j], b[j],
            config.internal_margin_phi,
        )
        for i, j in COLLISION_PAIR_INDICES
    ]
    for (i, j), active in zip(pair_indices.tolist(), pair_mask.tolist()):
        margin = (
            config.external_torso_margin_phi
            if i == TORSO_BODY_INDEX
            else config.external_margin_phi
        )
        phi = config._capsule_barrier(
            RADII[i], a[i], b[i],
            human_capsules[j, 6], human_capsules[j, :3],
            human_capsules[j, 3:6],
            margin,
        )
        barriers.append(phi if active else jnp.array(1.0))
    return jnp.stack(barriers)


def _barrier_args(q_legs, human_capsules, pair_indices, pair_mask):
    """The arguments of h_1 after the state, for capsule mode."""
    return (
        q_legs, jnp.asarray(human_capsules),
        jnp.asarray(pair_indices), jnp.asarray(pair_mask),
        jnp.zeros((1, 4), dtype=jnp.int32), jnp.zeros(1, dtype=bool),
    )


CONFIG_ARGS = dict(
    internal_margin_phi=0.08,
    external_margin_phi=0.5,
    external_torso_margin_phi=0.1,
    external_pair_slots=PAIR_SLOTS,
)


@pytest.fixture(scope='module')
def plain_config():
    return G1CollisionCBFConfig(**CONFIG_ARGS)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_vectorized_capsule_barriers_match_the_per_pair_loop(
        plain_config, seed):
    config = plain_config
    z, q_legs, human_capsules, pair_indices, pair_mask = _scenario(seed)
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)

    def barriers(zz):
        return config.h_1(zz, *args)

    def per_pair(zz):
        return _per_pair_barriers(
            config, zz, q_legs, human_capsules, pair_indices, pair_mask,
        )

    h = barriers(z)
    assert h.shape == (len(COLLISION_PAIR_INDICES) + PAIR_SLOTS,)
    np.testing.assert_allclose(h, per_pair(z), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        jax.jacfwd(barriers)(z), jax.jacfwd(per_pair)(z),
        rtol=1e-9, atol=1e-12,
    )


# ----------------------------------------------------------------------
# Shape of the QP: self-collision rows, then one row per external slot
# ----------------------------------------------------------------------

def test_barrier_rows_are_the_self_pairs_and_the_external_slots(plain_config):
    config = plain_config
    z, q_legs, human_capsules, pair_indices, pair_mask = _scenario(0)
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)
    rows = N_SELF_PAIRS + PAIR_SLOTS

    assert config.num_internal_barriers == N_SELF_PAIRS
    assert config.num_external_barriers == PAIR_SLOTS
    # cbfpy takes the row count from h_1 evaluated on the dummy init_args.
    assert config.num_cbf == rows
    assert config.h_1(z, *args).shape == (rows,)
    assert config.alpha_gains.shape == (rows,)
    assert config.alpha(jnp.ones(rows), *args).shape == (rows,)
    # Nothing but the pairs: with every slot masked out, the rows after the
    # self-collision ones are the masked value.
    masked = config.h_1(z, *_barrier_args(
        q_legs, human_capsules, pair_indices, np.zeros(PAIR_SLOTS, dtype=bool),
    ))
    np.testing.assert_array_equal(masked[N_SELF_PAIRS:], 1.0)
    np.testing.assert_array_equal(
        masked[:N_SELF_PAIRS], config.h_1(z, *args)[:N_SELF_PAIRS],
    )


def test_barrier_arguments_are_the_legs_the_humans_and_the_pair_selection(
        plain_config):
    # The node passes these positionally, in this order, to the warm-up call
    # and on every tick; the dummy init_args of the config follow it too.
    barrier_arguments = [
        'q_legs', 'human_capsules', 'active_pair_indices',
        'active_pair_mask', 'active_internal_indices',
        'active_internal_mask',
    ]

    h_1 = inspect.signature(G1CollisionCBFConfig.h_1).parameters
    alpha = inspect.signature(G1CollisionCBFConfig.alpha).parameters
    assert list(h_1) == ['self', 'z'] + barrier_arguments + ['kwargs']
    assert list(alpha) == ['self', 'h'] + barrier_arguments + ['kwargs']
    assert [np.shape(arg) for arg in plain_config.init_args] == [
        (N_LEG_JOINTS,), (N_HUMAN_CAPSULES, 7), (PAIR_SLOTS, 2),
        (PAIR_SLOTS,), (1, 4), (1,),
    ]


def test_torso_pairs_get_their_own_gain_and_the_other_rows_do_not(
        plain_config):
    # A copy with other gains evaluates alpha as a config built with them,
    # without paying for a second construction.
    config = copy.copy(plain_config)
    config.internal_gamma = 3.0
    config.external_gamma = 2.0
    config.external_torso_gamma = 0.25
    _z, q_legs, human_capsules, pair_indices, pair_mask = _scenario(0)
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)

    gains = np.asarray(
        config.alpha(jnp.ones(N_SELF_PAIRS + PAIR_SLOTS), *args)
    )

    np.testing.assert_array_equal(gains[:N_SELF_PAIRS], 3.0)
    np.testing.assert_array_equal(
        gains[N_SELF_PAIRS:],
        np.where(pair_indices[:, 0] == TORSO_BODY_INDEX, 0.25, 2.0),
    )
    assert (pair_indices[:, 0] == TORSO_BODY_INDEX).any()
    assert (pair_indices[:, 0] != TORSO_BODY_INDEX).any()


SPHERE_CONFIG_ARGS = dict(
    collision_geometry='spheres',
    human_half_lengths=HUMAN_HALF_LENGTHS,
    human_radii=HUMAN_RADII,
    external_pair_slots=2,
    internal_pair_slots=2,
)


@pytest.fixture(scope='module')
def sphere_config():
    return G1CollisionCBFConfig(**SPHERE_CONFIG_ARGS)


def test_sphere_counts_repeat_one_human_for_every_human(sphere_config):
    config = sphere_config
    one_human = compute_human_sphere_counts(HUMAN_HALF_LENGTHS, HUMAN_RADII)

    assert config.human_sphere_counts == [
        one_human[k % len(one_human)] for k in range(N_HUMAN_CAPSULES)
    ]
    assert config.max_human_spheres == max(one_human)


def test_sphere_mode_rows_are_the_internal_and_external_sphere_pairs(
        sphere_config):
    config = sphere_config
    external_rows = (
        SPHERE_CONFIG_ARGS['external_pair_slots']
        * config.max_robot_spheres * config.max_human_spheres
    )

    assert config.num_internal_barriers == (
        SPHERE_CONFIG_ARGS['internal_pair_slots']
    )
    assert config.num_external_barriers == external_rows
    assert config.num_cbf == (
        config.num_internal_barriers + config.num_external_barriers
    )
    assert config.alpha_gains.shape == (config.num_cbf,)


# ----------------------------------------------------------------------
# Cost weights and the base yaw as a 12th control
# ----------------------------------------------------------------------

YAW_INDEX = N_CONTROLLED_JOINTS
YAW_WEIGHTS = np.array(
    [1.0, 2.0, 0.5, 4.0, 1.0, 3.0, 0.25, 1.0, 8.0, 1.0, 2.0, 5.0],
)
MAX_YAW_RATE = 0.7


@pytest.fixture(scope='module')
def yaw_config():
    return G1CollisionCBFConfig(
        **CONFIG_ARGS,
        cost_weights=YAW_WEIGHTS,
        base_yaw_control=True,
        max_yaw_rate=MAX_YAW_RATE,
    )


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _turn_humans(human_capsules, angle):
    """The capsules after turning them by ``angle`` about the pelvis z axis."""
    turned = np.array(human_capsules)
    turned[:, :3] = turned[:, :3] @ _rot_z(angle).T
    turned[:, 3:6] = turned[:, 3:6] @ _rot_z(angle).T
    return turned


def test_cost_weights_scale_the_qp_objective(yaw_config):
    z = jnp.ones(YAW_INDEX + 1)
    u_des = jnp.arange(YAW_INDEX + 1.0) - 4.0

    np.testing.assert_array_equal(
        yaw_config.P(z, u_des), 2.0 * np.diag(YAW_WEIGHTS),
    )
    np.testing.assert_array_equal(
        yaw_config.q(z, u_des), -2.0 * YAW_WEIGHTS * np.asarray(u_des),
    )


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ({'cost_weights': np.ones(N_CONTROLLED_JOINTS + 1)}, 'entries'),
        (
            {
                'cost_weights': np.ones(N_CONTROLLED_JOINTS),
                'base_yaw_control': True,
            },
            'entries',
        ),
        ({'cost_weights': [0.0] + [1.0] * 10}, 'finite and positive'),
        ({'cost_weights': [-1.0] + [1.0] * 10}, 'finite and positive'),
        ({'cost_weights': [np.nan] + [1.0] * 10}, 'finite and positive'),
        ({'cost_weights': [np.inf] + [1.0] * 10}, 'finite and positive'),
        ({'base_yaw_control': True, 'max_yaw_rate': 0.0}, 'max_yaw_rate'),
        ({'base_yaw_control': True, 'max_yaw_rate': np.nan}, 'max_yaw_rate'),
    ],
)
def test_invalid_cost_weights_and_yaw_rate_are_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        G1CollisionCBFConfig(**CONFIG_ARGS, **arguments)


def test_default_arguments_keep_the_unweighted_eleven_joint_problem(
        plain_config):
    explicit = G1CollisionCBFConfig(
        **CONFIG_ARGS,
        cost_weights=np.ones(N_CONTROLLED_JOINTS),
        base_yaw_control=False,
        max_yaw_rate=MAX_YAW_RATE,
    )
    z, q_legs, human_capsules, pair_indices, pair_mask = _scenario(0)
    u_des = jnp.linspace(-1.5, 1.5, N_CONTROLLED_JOINTS)
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)

    assert (plain_config.n, plain_config.m) == (
        N_CONTROLLED_JOINTS, N_CONTROLLED_JOINTS,
    )
    assert plain_config.u_max == (2.0,) * N_CONTROLLED_JOINTS
    assert plain_config.u_min == (-2.0,) * N_CONTROLLED_JOINTS
    # The objective cbfpy uses when P and q are not overridden.
    np.testing.assert_array_equal(
        plain_config.P(z, u_des), CBFConfig.P(plain_config, z, u_des),
    )
    np.testing.assert_array_equal(
        plain_config.q(z, u_des), CBFConfig.q(plain_config, z, u_des),
    )

    np.testing.assert_array_equal(
        explicit.h_1(z, *args), plain_config.h_1(z, *args),
    )
    np.testing.assert_array_equal(
        explicit.P(z, u_des), plain_config.P(z, u_des),
    )
    np.testing.assert_array_equal(
        explicit.q(z, u_des), plain_config.q(z, u_des),
    )
    assert (explicit.n, explicit.m) == (plain_config.n, plain_config.m)
    assert explicit.u_max == plain_config.u_max
    assert explicit.u_min == plain_config.u_min


def test_base_yaw_adds_a_twelfth_state_and_control(plain_config, yaw_config):
    assert (yaw_config.n, yaw_config.m) == (YAW_INDEX + 1, YAW_INDEX + 1)
    assert yaw_config.u_max == (2.0,) * N_CONTROLLED_JOINTS + (MAX_YAW_RATE,)
    assert yaw_config.u_min == (
        (-2.0,) * N_CONTROLLED_JOINTS + (-MAX_YAW_RATE,)
    )
    z = jnp.zeros(YAW_INDEX + 1)
    np.testing.assert_array_equal(yaw_config.f(z), np.zeros(YAW_INDEX + 1))
    np.testing.assert_array_equal(yaw_config.g(z), np.eye(YAW_INDEX + 1))
    assert yaw_config.num_cbf == plain_config.num_cbf


def test_base_yaw_state_equals_turning_the_humans_back(
        plain_config, yaw_config):
    z, q_legs, human_capsules, pair_indices, pair_mask = _scenario(1)
    psi = 0.3

    # Turning the base by psi leaves the robot where it is in the pelvis
    # frame and turns the humans by -psi in it.
    expected = plain_config.h_1(z, *_barrier_args(
        q_legs, _turn_humans(human_capsules, -psi), pair_indices, pair_mask,
    ))
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)
    h = yaw_config.h_1(jnp.append(z, psi), *args)
    unturned = plain_config.h_1(z, *args)

    np.testing.assert_allclose(h, expected, rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(h - unturned)) > 1e-3
    np.testing.assert_allclose(
        yaw_config.h_1(jnp.append(z, 0.0), *args), unturned,
        rtol=1e-12, atol=1e-15,
    )


def test_base_yaw_gradient_acts_on_humans_and_not_on_self_collision(
        plain_config, yaw_config):
    z = jnp.array(CONTROLLED_JOINT_DEFAULTS)
    q_legs = jnp.zeros(N_LEG_JOINTS)
    # One upright human capsule ahead and to the left of the left arm, well
    # away from the yaw axis; the other slots are masked out.
    human_capsules = np.zeros((N_HUMAN_CAPSULES, 7))
    human_capsules[0] = [0.35, 0.30, -0.3, 0.35, 0.30, 0.2, 0.08]
    pair_indices = np.zeros((PAIR_SLOTS, 2), dtype=np.int32)
    pair_indices[0] = [BODY_INDEX['left_arm'], 0]
    pair_mask = np.zeros(PAIR_SLOTS, dtype=bool)
    pair_mask[0] = True
    arm_row = N_SELF_PAIRS
    args = _barrier_args(q_legs, human_capsules, pair_indices, pair_mask)

    def directional_derivative(config, state, direction):
        return np.asarray(jax.jvp(
            lambda zz: config.h_1(zz, *args),
            (state,), (jnp.asarray(direction),),
        )[1])

    yaw_direction = np.zeros(YAW_INDEX + 1)
    yaw_direction[YAW_INDEX] = 1.0
    d_psi = directional_derivative(
        yaw_config, jnp.append(z, 0.0), yaw_direction,
    )

    # The yaw moves the one active robot-human row and no other row: not
    # the self-collision rows, and not the masked slots that end the vector.
    assert d_psi.shape == (N_SELF_PAIRS + PAIR_SLOTS,)
    np.testing.assert_array_equal(d_psi[:N_SELF_PAIRS], 0.0)
    np.testing.assert_array_equal(d_psi[arm_row + 1:], 0.0)
    assert abs(d_psi[arm_row]) > 1e-3
    # The yaw leaves the joint sensitivities as they are without it.
    joint_direction = np.linspace(-1.0, 1.0, N_CONTROLLED_JOINTS)
    np.testing.assert_allclose(
        directional_derivative(
            yaw_config, jnp.append(z, 0.0), np.append(joint_direction, 0.0),
        ),
        directional_derivative(plain_config, z, joint_direction),
        rtol=1e-9, atol=1e-12,
    )

    def barriers_with_humans_turned(angle):
        return np.asarray(plain_config.h_1(z, *_barrier_args(
            q_legs, _turn_humans(human_capsules, angle),
            pair_indices, pair_mask,
        )))

    eps = 1e-4
    unturned = barriers_with_humans_turned(0.0)
    turned_back = barriers_with_humans_turned(-eps)
    clearance_rate = (turned_back[arm_row] - unturned[arm_row]) / eps
    assert np.sign(clearance_rate) == np.sign(d_psi[arm_row])
    assert d_psi[arm_row] == pytest.approx(clearance_rate, rel=1e-2)


def test_base_yaw_has_no_say_without_an_active_human_pair(yaw_config):
    z, q_legs, human_capsules, pair_indices, _mask = _scenario(2)
    args = _barrier_args(
        q_legs, human_capsules, pair_indices,
        np.zeros(PAIR_SLOTS, dtype=bool),
    )

    yaw_column = np.asarray(
        jax.jacfwd(lambda zz: yaw_config.h_1(zz, *args))(jnp.append(z, 0.0))
    )[:, YAW_INDEX]

    np.testing.assert_array_equal(yaw_column, 0.0)


def test_base_yaw_state_equals_turning_the_humans_back_in_sphere_mode(
        sphere_config):
    plain = sphere_config
    # A copy with the flag set evaluates the same barriers as a config built
    # with base_yaw_control, without paying for a second construction.
    with_yaw = copy.copy(sphere_config)
    with_yaw.base_yaw_control = True
    z, q_legs, human_capsules, _pairs, _mask = _scenario(3)
    pair_indices = np.array(
        [[BODY_INDEX['left_arm'], 4], [TORSO_BODY_INDEX, 9]],
        dtype=np.int32,
    )
    pair_mask = np.array([True, True])
    internal = (
        jnp.array([[1, 0, 2, 0], [3, 0, 4, 0]], dtype=jnp.int32),
        jnp.array([True, True]),
    )
    psi = -0.25

    def barriers(config, state, humans):
        args = _barrier_args(q_legs, humans, pair_indices, pair_mask)
        return np.asarray(config.h_1(state, *args[:4], *internal))

    h = barriers(with_yaw, jnp.append(z, psi), human_capsules)
    expected = barriers(plain, z, _turn_humans(human_capsules, -psi))

    assert h.shape == (plain.num_cbf,)
    np.testing.assert_allclose(h, expected, rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(h - barriers(plain, z, human_capsules))) > 1e-3
