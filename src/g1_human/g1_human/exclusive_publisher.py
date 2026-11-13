"""A publisher that gives up its topic to any other publisher."""


class ExclusivePublisher:
    """Publish on a topic only while this is its single publisher.

    The simulated skeletons go out on the topic of the real ZED fusion node.
    Its subscriber, human_mapping, keeps one message, so two publishers
    would make it alternate between the real and the simulated people, or
    blend them when their tracking ids match. Once a second publisher shows
    up in the ROS graph this one logs an error, removes itself from the
    topic and stays silent until its node restarts.
    """

    def __init__(self, node, msg_type, topic, qos, check_period_sec=1.0):
        self._node = node
        self._publisher = node.create_publisher(msg_type, topic, qos)
        self.topic_name = self._publisher.topic_name
        self._timer = node.create_timer(check_period_sec, self.check)

    @property
    def active(self):
        return self._publisher is not None

    def check(self):
        """Stop publishing if the topic has another publisher."""
        if self._publisher is None:
            return
        count = self._node.count_publishers(self.topic_name)
        if count <= 1:
            return
        self._node.get_logger().error(
            f'{self.topic_name} has {count} publishers. Simulated skeletons '
            'must not share it with a real ZED fusion node or a second '
            'simulation, so this node stops publishing them until it is '
            'restarted. Launch with publish_skeletons:=false next to a '
            'real ZED.'
        )
        self._node.destroy_publisher(self._publisher)
        self._publisher = None
        self._timer.cancel()

    def publish(self, msg):
        if self._publisher is not None:
            self._publisher.publish(msg)
