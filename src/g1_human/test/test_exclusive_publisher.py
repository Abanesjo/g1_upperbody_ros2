from types import SimpleNamespace

from g1_human.exclusive_publisher import ExclusivePublisher


class _FakeNode:
    def __init__(self):
        self.publishers_on_topic = 1
        self.published = []
        self.errors = []
        self.destroyed = []
        self.timers = []
        self.counted = []

    def create_publisher(self, msg_type, topic, qos):
        return SimpleNamespace(
            topic_name=f'/resolved{topic}', publish=self.published.append,
        )

    def create_timer(self, period_sec, callback):
        timer = SimpleNamespace(
            period_sec=period_sec, callback=callback, cancelled=False,
        )
        timer.cancel = lambda: setattr(timer, 'cancelled', True)
        self.timers.append(timer)
        return timer

    def count_publishers(self, topic):
        self.counted.append(topic)
        return self.publishers_on_topic

    def destroy_publisher(self, publisher):
        self.destroyed.append(publisher)

    def get_logger(self):
        return SimpleNamespace(error=self.errors.append)


def _publisher():
    node = _FakeNode()
    return node, ExclusivePublisher(node, object, '/skeletons', None)


def test_publishes_while_it_is_the_only_publisher():
    node, publisher = _publisher()

    (timer,) = node.timers
    assert timer.period_sec == 1.0
    timer.callback()
    publisher.publish('first')

    assert publisher.active
    assert publisher.topic_name == '/resolved/skeletons'
    # The resolved name: count_publishers applies no remapping.
    assert node.counted == ['/resolved/skeletons']
    assert node.published == ['first']
    assert node.errors == []


def test_second_publisher_silences_it_for_good():
    node, publisher = _publisher()
    publisher.publish('before')

    node.publishers_on_topic = 2
    node.timers[0].callback()
    publisher.publish('while shared')

    assert not publisher.active
    assert node.published == ['before']
    assert len(node.destroyed) == 1
    assert node.timers[0].cancelled
    assert len(node.errors) == 1
    assert '/resolved/skeletons has 2 publishers' in node.errors[0]

    # The other publisher leaving does not bring it back.
    node.publishers_on_topic = 0
    publisher.check()
    publisher.publish('after')

    assert not publisher.active
    assert node.published == ['before']
    assert len(node.errors) == 1
    assert len(node.destroyed) == 1
