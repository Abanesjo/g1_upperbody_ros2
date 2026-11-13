import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch.utilities import perform_substitutions


_LAUNCH = Path(__file__).parents[1] / 'launch' / 'g1_human_manual.launch.py'
_SPEC = importlib.util.spec_from_file_location('g1_human_manual_launch', _LAUNCH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_launch_arguments_and_defaults():
    context = LaunchContext()
    arguments = {
        entity.name: perform_substitutions(context, entity.default_value)
        for entity in _MODULE.generate_launch_description().entities
        if isinstance(entity, DeclareLaunchArgument)
    }

    assert arguments == {
        'use_sim_time': 'false',
        'num_humans': '1',
        'human_x': '0.5',
        'human_y': '0.0',
        'human_yaw_deg': '0.0',
        'human_spacing': '1.0',
        'publish_skeletons': 'true',
        'skeleton_topic': '/zed_fusion/body_trk/skeletons',
    }


def test_one_human_keeps_the_previous_default_pose():
    assert _MODULE.human_layout(1, 0.5, 0.0, 0.0, 1.0) == [
        ('human_0', 0.5, 0.0, 0.0),
    ]


def test_humans_form_a_row_centred_on_the_given_position():
    layout = _MODULE.human_layout(3, 0.5, 0.2, 90.0, 1.0)

    assert [namespace for namespace, *_ in layout] == [
        'human_0', 'human_1', 'human_2',
    ]
    assert [y for _, _, y, _ in layout] == pytest.approx([-0.8, 0.2, 1.2])
    assert all(x == 0.5 and yaw == 90.0 for _, x, _, yaw in layout)


def test_fewer_than_one_human_is_rejected():
    with pytest.raises(ValueError):
        _MODULE.human_layout(0, 0.5, 0.0, 0.0, 1.0)


def _nodes(num_humans, publish_skeletons, skeleton_topic='/skeletons'):
    return _MODULE.node_descriptions(
        _MODULE.human_layout(num_humans, 0.5, 0.0, 0.0, 1.0),
        {'rate': 50.0, 'human_id': 7, 'skeleton_confidence': 1.0},
        False, publish_skeletons, skeleton_topic,
    )


def _by_executable(nodes, executable):
    return [node for node in nodes if node['executable'] == executable]


def test_every_human_publishes_its_skeleton_in_its_own_namespace():
    humans = _by_executable(_nodes(2, True), 'g1_human_node')

    assert [node['namespace'] for node in humans] == ['human_0', 'human_1']
    for index, node in enumerate(humans):
        for topic in ('skeletons', 'colliders', 'joint_commands', 'pose_command'):
            assert (
                f'/human/{topic}', f'/human_{index}/{topic}',
            ) in node['remappings']
        (parameters,) = node['parameters']
        assert parameters['publish_skeletons'] is True
        # The launch's values win over the ones in human.yaml.
        assert parameters['human_id'] == index
        assert parameters['skeleton_confidence'] == (90.0 if index == 0 else 60.0)
        assert parameters['rate'] == 50.0


def test_skeletons_of_all_humans_are_merged_into_the_skeleton_topic():
    nodes = _nodes(2, True, '/zed_fusion/body_trk/skeletons')

    (merge,) = _by_executable(nodes, 'skeleton_merge_node')
    (parameters,) = merge['parameters']
    assert parameters['input_topics'] == [
        '/human_0/skeletons', '/human_1/skeletons',
    ]
    assert parameters['output_topic'] == '/zed_fusion/body_trk/skeletons'
    assert 'namespace' not in merge and 'remappings' not in merge

    (colliders,) = _by_executable(nodes, 'collider_merge_node')
    assert colliders['parameters'][0]['input_topics'] == [
        '/human_0/colliders', '/human_1/colliders',
    ]
    assert colliders['parameters'][0]['output_topic'] == '/human/colliders'


def test_without_skeletons_nothing_publishes_or_merges_them():
    nodes = _nodes(2, False)

    assert _by_executable(nodes, 'skeleton_merge_node') == []
    for node in _by_executable(nodes, 'g1_human_node'):
        assert node['parameters'][0]['publish_skeletons'] is False


@pytest.mark.parametrize('publish_skeletons, merge_nodes', [
    ('true', 1), ('false', 0),
])
def test_launch_starts_the_described_nodes(publish_skeletons, merge_nodes):
    context = LaunchContext()
    context.launch_configurations.update({
        'use_sim_time': 'false',
        'num_humans': '2',
        'human_x': '0.5',
        'human_y': '0.0',
        'human_yaw_deg': '0.0',
        'human_spacing': '1.0',
        'publish_skeletons': publish_skeletons,
        'skeleton_topic': '/zed_fusion/body_trk/skeletons',
    })

    executables = [
        action.node_executable for action in _MODULE._launch_humans(context)
    ]

    assert executables.count('g1_human_node') == 2
    assert executables.count('human_control_gui') == 2
    assert executables.count('collider_merge_node') == 1
    assert executables.count('skeleton_merge_node') == merge_nodes


def test_human_zero_is_the_most_confident_skeleton():
    parameters = [_MODULE.skeleton_parameters(i, True) for i in range(3)]

    assert [p['human_id'] for p in parameters] == [0, 1, 2]
    assert [p['skeleton_confidence'] for p in parameters] == [90.0, 60.0, 60.0]
    assert all(p['publish_skeletons'] is True for p in parameters)
    assert _MODULE.skeleton_parameters(0, False)['publish_skeletons'] is False
