import unittest
from thinking_guard.detector import GuardConfig, LoopDetector, StallClock, normalize_thought


class TestNormalize(unittest.TestCase):
    def test_collapses_and_lowercases_and_trims_punctuation(self):
        self.assertEqual(normalize_thought("  Let me CHECK!  \n"), "let me check")


class TestLoopDetector(unittest.TestCase):
    def test_repeated_thought_trips_on_third(self):
        d = LoopDetector(GuardConfig(repeat_threshold=3))
        self.assertFalse(d.feed_reasoning("I need to verify the schema carefully.\n\n"))
        self.assertFalse(d.feed_reasoning("I need to verify the schema carefully.\n\n"))
        self.assertTrue(d.feed_reasoning("I need to verify the schema carefully.\n\n"))

    def test_short_interjections_do_not_trip(self):
        d = LoopDetector(GuardConfig(repeat_threshold=3, min_thought_chars=24))
        for _ in range(10):
            self.assertFalse(d.feed_reasoning("OK.\n\n"))

    def test_distinct_thoughts_do_not_trip(self):
        d = LoopDetector(GuardConfig(repeat_threshold=3))
        for t in ("First I read the file.", "Then I run the tests.", "Finally I commit."):
            self.assertFalse(d.feed_reasoning(t + "\n\n"))

    def test_disarm_stops_detection(self):
        d = LoopDetector(GuardConfig(repeat_threshold=3))
        d.disarm()
        self.assertTrue(d.disarmed)
        for _ in range(5):
            self.assertFalse(d.feed_reasoning("same long thought repeated here.\n\n"))


class TestStallClock(unittest.TestCase):
    def test_stall_after_gap(self):
        now = [0.0]
        c = StallClock(GuardConfig(stall_seconds=90.0, attempt_max_seconds=300.0), lambda: now[0])
        c.start_attempt()
        now[0] = 89.0
        self.assertFalse(c.stalled())
        now[0] = 91.0
        self.assertTrue(c.stalled())

    def test_mark_resets_gap(self):
        now = [0.0]
        c = StallClock(GuardConfig(stall_seconds=90.0, attempt_max_seconds=300.0), lambda: now[0])
        c.start_attempt()
        now[0] = 80.0
        c.mark()
        now[0] = 130.0
        self.assertFalse(c.stalled())

    def test_attempt_cap_is_hard_stop(self):
        now = [0.0]
        c = StallClock(GuardConfig(stall_seconds=90.0, attempt_max_seconds=100.0), lambda: now[0])
        c.start_attempt()
        now[0] = 80.0
        c.mark()
        now[0] = 105.0
        self.assertTrue(c.stalled())


if __name__ == "__main__":
    unittest.main()
