from rclpy.time import Time
from zed_msgs.msg import Object, ObjectsStamped

from g1_human.skeleton_merge import SkeletonMerger


def _skeletons(body_ids, frame_id='world', stamp_sec=10.0):
    msg = ObjectsStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp = Time(seconds=stamp_sec).to_msg()
    for body_id in body_ids:
        obj = Object()
        obj.label_id = body_id
        msg.objects.append(obj)
    return msg


def _ids(msg):
    return [obj.label_id for obj in msg.objects]


def test_fresh_sources_are_concatenated_in_source_order():
    merger = SkeletonMerger(3, stale_timeout_sec=0.2)
    merger.update(2, _skeletons([2]), Time(seconds=10.0))
    merger.update(0, _skeletons([0]), Time(seconds=10.0))
    merger.update(1, _skeletons([1, 7]), Time(seconds=10.05))

    merged, skipped = merger.merge(Time(seconds=10.1))

    assert isinstance(merged, ObjectsStamped)
    assert _ids(merged) == [0, 1, 7, 2]
    assert merged.header.frame_id == 'world'
    assert skipped == []


def test_stale_source_is_dropped_while_the_others_stay():
    merger = SkeletonMerger(3, stale_timeout_sec=0.2)
    merger.update(0, _skeletons([0]), Time(seconds=10.0))
    merger.update(1, _skeletons([1]), Time(seconds=9.7))
    merger.update(2, _skeletons([2]), Time(seconds=10.0))

    merged, skipped = merger.merge(Time(seconds=10.1))

    assert _ids(merged) == [0, 2]
    assert skipped == [(1, 'stale by 0.400s')]


def test_merged_message_takes_the_frame_of_the_first_fresh_source():
    merger = SkeletonMerger(3, stale_timeout_sec=0.2)
    merger.update(0, _skeletons([0], frame_id='map'), Time(seconds=9.0))
    merger.update(1, _skeletons([1], frame_id='world'), Time(seconds=10.0))
    merger.update(
        2, _skeletons([2], frame_id='fusion_world'), Time(seconds=10.0),
    )

    merged, skipped = merger.merge(Time(seconds=10.0))

    assert _ids(merged) == [1]
    assert merged.header.frame_id == 'world'
    assert skipped == [
        (0, 'stale by 1.000s'),
        (2, "frame 'fusion_world' is not 'world'"),
    ]


def test_merged_stamp_is_the_newest_included_stamp():
    merger = SkeletonMerger(3, stale_timeout_sec=0.2)
    merger.update(0, _skeletons([0], stamp_sec=9.95), Time(seconds=10.0))
    merger.update(1, _skeletons([1], stamp_sec=9.9), Time(seconds=10.0))
    # Newer, but stale, so it does not count.
    merger.update(2, _skeletons([2], stamp_sec=9.99), Time(seconds=9.5))

    merged, _ = merger.merge(Time(seconds=10.0))

    assert merged.header.stamp == Time(seconds=9.95).to_msg()


def test_merged_stamp_advances_while_one_source_stalls():
    # human_mapping steps its filters by the stamp difference, so the stamp
    # must follow the sources that keep publishing.
    merger = SkeletonMerger(2, stale_timeout_sec=0.2)
    merger.update(1, _skeletons([1], stamp_sec=10.0), Time(seconds=10.0))
    stamps = []
    for tick in range(1, 5):
        now = 10.0 + 0.02 * tick
        merger.update(0, _skeletons([0], stamp_sec=now), Time(seconds=now))
        merged, _ = merger.merge(Time(seconds=now))
        assert _ids(merged) == [0, 1]
        stamps.append(Time.from_msg(merged.header.stamp).nanoseconds)

    assert stamps == sorted(set(stamps))


def test_nothing_is_merged_while_no_source_is_fresh():
    merger = SkeletonMerger(2, stale_timeout_sec=0.2)

    assert merger.merge(Time(seconds=10.0)) == (
        None, [(0, 'nothing received'), (1, 'nothing received')],
    )

    merger.update(1, _skeletons([1]), Time(seconds=10.0))
    merged, _ = merger.merge(Time(seconds=11.0))
    assert merged is None
