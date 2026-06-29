#!/usr/bin/env python3
"""Tests for label_feedback.py.

Run with:  python -m unittest test_label_feedback -v
"""
import unittest

import label_feedback as lf


def _row(message, name="Test User", **extra):
    base = {"id": "1", "date": "2026-06-22", "name": name,
            "email": "test@example.com", "channel": "email", "message": message}
    base.update(extra)
    return base


class SentimentTests(unittest.TestCase):
    def test_negative(self):
        self.assertEqual(lf.classify_sentiment("this is unacceptable and broken"),
                         "negative")

    def test_positive(self):
        self.assertEqual(lf.classify_sentiment("i love this, it is fantastic"),
                         "positive")

    def test_neutral(self):
        self.assertEqual(lf.classify_sentiment("does the pro plan include this"),
                         "neutral")


class TopicTests(unittest.TestCase):
    def test_billing(self):
        self.assertEqual(lf.classify_topic("i was charged twice, please refund"),
                         "billing")

    def test_privacy_takes_priority(self):
        # Mentions invoices (billing) but the privacy signal must win.
        self.assertEqual(
            lf.classify_topic("i could see another customer's invoices"),
            "privacy/security")

    def test_data_loss(self):
        self.assertEqual(
            lf.classify_topic("my projects disappeared, three days of work"),
            "data loss")

    def test_unmatched_is_other(self):
        self.assertEqual(lf.classify_topic("xyzzy plugh"), "other")


class SeverityTests(unittest.TestCase):
    def test_critical(self):
        self.assertEqual(lf.classify_severity("charged twice and over its limit"),
                         "critical")

    def test_high(self):
        self.assertEqual(lf.classify_severity("this is the third outage this month"),
                         "high")

    def test_medium(self):
        self.assertEqual(lf.classify_severity("the reports are slow and frustrating"),
                         "medium")

    def test_low_fallthrough(self):
        self.assertEqual(lf.classify_severity("would love a dark mode someday"),
                         "low")


class LabelRowTests(unittest.TestCase):
    def test_adds_all_three_labels(self):
        labeled = lf.label_row(_row("i cannot log in, invalid session, fix it now."))
        self.assertEqual(labeled["topic"], "authentication")
        self.assertEqual(labeled["severity"], "high")
        self.assertEqual(labeled["sentiment"], "negative")

    def test_preserves_original_fields(self):
        labeled = lf.label_row(_row("hello", name="Jane Doe"))
        self.assertEqual(labeled["name"], "Jane Doe")
        self.assertEqual(labeled["email"], "test@example.com")


class ReplyTests(unittest.TestCase):
    def test_reply_uses_first_name_and_topic_template(self):
        row = lf.label_row(_row("i was charged twice, refund it", name="Andre Wijaya"))
        reply = lf.draft_reply(row)
        self.assertIn("Hi Andre", reply)
        self.assertIn("billing", reply)

    def test_reply_falls_back_to_default(self):
        row = {"name": "Sam", "topic": "something-unknown"}
        self.assertIn("Hi Sam", lf.draft_reply(row))


class SplitAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            lf.label_row(_row("charged twice, over its limit", name="A B")),   # critical
            lf.label_row(_row("third outage this month", name="C D")),         # high
            lf.label_row(_row("reports are slow and frustrating", name="E F")),# medium
            lf.label_row(_row("would love a dark mode", name="G H")),          # low
        ]

    def test_split_high_critical_from_rest(self):
        escalate = [r for r in self.rows if r["severity"] in ("high", "critical")]
        triage = [r for r in self.rows if r["severity"] not in ("high", "critical")]
        self.assertEqual(len(escalate), 2)
        self.assertEqual(len(triage), 2)
        # No overlap, full coverage.
        self.assertEqual(len(escalate) + len(triage), len(self.rows))

    def test_escalation_email_lists_every_escalation(self):
        escalate = [r for r in self.rows if r["severity"] in ("high", "critical")]
        body = lf.build_escalation_email(escalate)
        self.assertIn("2 new high/critical", body)
        for r in escalate:
            self.assertIn(r["name"], body)
            self.assertIn("Suggested reply:", body)

    def test_triage_log_lists_only_the_rest(self):
        triage = [r for r in self.rows if r["severity"] not in ("high", "critical")]
        log = lf.build_triage_log(triage)
        self.assertIn("2 lower-severity", log)
        self.assertIn("E F", log)
        # Escalation customers must NOT appear in the triage log.
        self.assertNotIn("A B", log)


if __name__ == "__main__":
    unittest.main()
