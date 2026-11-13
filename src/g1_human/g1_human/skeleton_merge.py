"""Concatenate the latest skeletons of several sources into one message."""

from zed_msgs.msg import ObjectsStamped

from g1_human.collider_merge import LatestMerger


class SkeletonMerger(LatestMerger):
    """Concatenate the objects of several ObjectsStamped sources.

    Freshness and frame follow LatestMerger, as for the colliders. The stamp
    is the newest of the merged sources: human_mapping takes the time step of
    its filters from the stamps, so a stamp that stood still while one source
    stalled would freeze every body in the message.
    """

    message_type = ObjectsStamped
    items_field = 'objects'
    newest_stamp = True
