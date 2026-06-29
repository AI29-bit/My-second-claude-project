#!/usr/bin/env python3
"""Label customer feedback with sentiment, topic, and severity.

Reads a feedback CSV, applies a transparent rule-based classifier to each
row, and writes three CSV outputs:

  * <output>/feedback_labeled.csv   - every row with its labels
  * <output>/feedback_escalate.csv  - only high / critical severity rows
  * <output>/feedback_triage.csv    - everything below high severity

Usage:
    python label_feedback.py [--input data/feedback.csv] [--output-dir output]

The classifier is intentionally keyword driven so the reasoning behind each
label is easy to read, audit, and tune. It does not call any external service.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #

# Words/phrases that signal a negative experience.
NEGATIVE_TERMS = [
    "unacceptable", "disappointed", "cannot", "can not", "can't", "crash",
    "crashes", "disappeared", "gone", "panicking", "outage", "fail", "failing",
    "failed", "bug", "broken", "wrong", "do not match", "does not match",
    "doesn't match", "confusing", "lost", "losing", "stuck", "too many",
    "slow", "frustrating", "cuts off", "cut off", "typo", "problem", "issue",
    "cancelling", "cancel", "over its limit", "charged twice", "invalid",
    "blocking", "thin", "lost my changes",
]

# Words/phrases that signal a positive experience.
POSITIVE_TERMS = [
    "great", "love", "fantastic", "thank you", "thanks", "kind", "snappier",
    "keep up the great work", "wish", "would love", "nice", "cherry on top",
    "appreciate", "awesome", "amazing", "happy",
]

# Topic detection: ordered so the most specific topics win. Each entry maps a
# topic label to the keywords that indicate it.
TOPIC_RULES = [
    ("privacy/security", [
        "another customer", "privacy", "personal data", "delete all of my",
        "see another", "data from your systems",
    ]),
    ("data loss", [
        "disappeared", "are just gone", "recover them", "lost my changes",
        "days of work",
    ]),
    ("billing", [
        "charged", "charge", "refund", "subscription", "invoice", "invoices",
        "billing", "payment", "upgrade to the annual", "pay you", "pricing",
        "plan include", "pro plan", "business plan",
    ]),
    ("authentication", [
        "log in", "login", "invalid session", "logging me out", "logs me out",
        "logged out",
    ]),
    ("outage/reliability", [
        "outage", "down", "cannot run our business",
    ]),
    ("performance", [
        "takes about", "seconds to load", "slow", "snappier", "speed",
    ]),
    ("data accuracy", [
        "do not match", "does not match", "doesn't match", "numbers", "figures",
    ]),
    ("crash/bug", [
        "crash", "crashes", "bug", "resets", "cuts off", "cut off", "typo",
    ]),
    ("support", [
        "support ticket", "nobody has replied", "support agent", "response time",
    ]),
    ("notifications", [
        "notification", "notifications",
    ]),
    ("feature request", [
        "would love to see", "integration", "dark mode", "keyboard shortcut",
        "keyboard shortcuts", "widget", "suggestion", "working example",
        "walkthrough",
    ]),
    ("documentation", [
        "api docs", "docs", "unclear", "example payload",
    ]),
    ("onboarding", [
        "onboarding", "invite my teammates", "invite my team", "started the trial",
        "set up", "get my whole team",
    ]),
    ("usability/ux", [
        "confusing", "could not find", "gave up", "hard to find",
    ]),
]

# Severity detection: ordered from most to least serious. The first rule whose
# keywords match decides the severity.
SEVERITY_RULES = [
    ("critical", [
        "another customer", "privacy", "personal data", "charged twice",
        "over its limit", "are just gone", "days of work", "delete all of my",
        "data from your systems",
    ]),
    ("high", [
        "cannot log in", "can not log in", "invalid session", "outage",
        "cancelling", "cancel our", "blocking my work", "crashes every time",
        "do not match", "does not match", "doesn't match", "payment keeps failing",
        "panicking", "now.", "fixed now", "immediately",
    ]),
    ("medium", [
        "support ticket", "nobody has replied", "disappointed", "slow",
        "frustrating", "too many", "logging me out", "logs me out", "stuck",
        "confusing", "could not find", "gave up", "cuts off", "cut off",
        "resets",
    ]),
    # Everything else falls through to "low".
]


def _contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def classify_sentiment(text: str) -> str:
    """Return positive / negative / neutral based on term balance."""
    neg = sum(1 for t in NEGATIVE_TERMS if t in text)
    pos = sum(1 for t in POSITIVE_TERMS if t in text)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"


def classify_topic(text: str) -> str:
    """Return the first matching topic, or 'other' if none match."""
    for topic, keywords in TOPIC_RULES:
        if _contains_any(text, keywords):
            return topic
    return "other"


def classify_severity(text: str) -> str:
    """Return critical / high / medium / low based on ordered rules."""
    for severity, keywords in SEVERITY_RULES:
        if _contains_any(text, keywords):
            return severity
    return "low"


def label_row(row: dict[str, str]) -> dict[str, str]:
    text = (row.get("message") or "").lower()
    labeled = dict(row)
    labeled["sentiment"] = classify_sentiment(text)
    labeled["topic"] = classify_topic(text)
    labeled["severity"] = classify_severity(text)
    return labeled


# --------------------------------------------------------------------------- #
# Escalation replies
# --------------------------------------------------------------------------- #

# A suggested customer-facing reply per topic. The support lead can tweak and
# send these. `{name}` is filled with the customer's first name.
REPLY_TEMPLATES = {
    "billing": (
        "Hi {name}, thanks for flagging this billing issue and I'm sorry for "
        "the trouble. I've escalated it to our billing team to investigate the "
        "charge and process any correction right away. You'll hear back from us "
        "today with confirmation."
    ),
    "authentication": (
        "Hi {name}, I'm sorry you're locked out. Our team is looking into the "
        "session error now as a priority. In the meantime, please try a full "
        "sign-out and clearing your browser cache, and we'll follow up the "
        "moment we have a fix."
    ),
    "data loss": (
        "Hi {name}, I understand how alarming missing work is, and I'm sorry. "
        "I've raised this with our engineering team to check our backups and "
        "recovery options for your account immediately. We'll update you as soon "
        "as we know what can be restored."
    ),
    "privacy/security": (
        "Hi {name}, thank you for reporting this — we take privacy and data "
        "protection extremely seriously. I've escalated this to our security "
        "team for urgent investigation and we will follow up with you directly "
        "on the outcome and any action taken."
    ),
    "outage/reliability": (
        "Hi {name}, I'm sorry for the repeated disruption — that's not the "
        "reliability you should expect. I've escalated this to our engineering "
        "team and flagged your account for a follow-up so we can explain what "
        "happened and what we're doing to prevent it."
    ),
    "crash/bug": (
        "Hi {name}, sorry for the crashes and lost changes — that's clearly "
        "blocking your work. I've logged a high-priority bug with reproduction "
        "details for our engineering team and we'll keep you posted on the fix."
    ),
    "data accuracy": (
        "Hi {name}, thanks for raising this — accurate reporting is critical and "
        "I understand you need to trust these figures. I've asked our team to "
        "reconcile the report against the live dashboard and we'll get back to "
        "you with an explanation as a priority."
    ),
}

DEFAULT_REPLY = (
    "Hi {name}, thank you for reaching out and I'm sorry for the trouble. I've "
    "escalated this to the right team for urgent attention and we'll follow up "
    "with you as soon as possible."
)


def draft_reply(row: dict[str, str]) -> str:
    """Return a suggested customer reply for an escalation row."""
    first_name = (row.get("name") or "there").split()[0]
    template = REPLY_TEMPLATES.get(row.get("topic", ""), DEFAULT_REPLY)
    return template.format(name=first_name)


def build_escalation_email(escalations: list[dict[str, str]]) -> str:
    """Compose the body of the escalation email to the support lead."""
    lines = [
        f"Hi team,",
        "",
        f"{len(escalations)} new high/critical feedback item(s) need attention. "
        "Suggested replies are drafted below for review before sending.",
        "",
    ]
    for row in escalations:
        lines.append("-" * 70)
        lines.append(
            f"#{row['id']} | {row['severity'].upper()} | {row['topic']} | "
            f"{row['name']} <{row['email']}> | {row['channel']} | {row['date']}"
        )
        lines.append("")
        lines.append(f"  Customer said: {row['message']}")
        lines.append("")
        lines.append(f"  Suggested reply: {draft_reply(row)}")
        lines.append("")
    lines.append("-" * 70)
    lines.append("")
    lines.append("Logged the remaining lower-severity items to the triage file.")
    return "\n".join(lines)


def build_triage_log(triage: list[dict[str, str]]) -> str:
    """Compose the plain-text triage log for non-escalation rows."""
    lines = [f"Triage log - {len(triage)} lower-severity item(s)", ""]
    for row in triage:
        lines.append(
            f"#{row['id']:>2} | {row['severity']:<6} | {row['sentiment']:<8} | "
            f"{row['topic']:<16} | {row['name']}: {row['message']}"
        )
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/feedback.csv", type=Path,
                        help="Path to the input feedback CSV (default: data/feedback.csv)")
    parser.add_argument("--output-dir", default="output", type=Path,
                        help="Directory for output CSVs (default: output)")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1

    with args.input.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            print("error: input CSV has no header row", file=sys.stderr)
            return 1
        labeled = [label_row(row) for row in reader]
        fieldnames = list(reader.fieldnames) + ["sentiment", "topic", "severity"]

    escalate = [r for r in labeled if r["severity"] in ("high", "critical")]
    triage = [r for r in labeled if r["severity"] not in ("high", "critical")]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "feedback_labeled.csv", labeled, fieldnames)
    write_csv(args.output_dir / "feedback_escalate.csv", escalate, fieldnames)
    write_csv(args.output_dir / "feedback_triage.csv", triage, fieldnames)

    # Escalation email body (drafted replies) and the triage log for the rest.
    (args.output_dir / "escalation_email.txt").write_text(
        build_escalation_email(escalate), encoding="utf-8")
    (args.output_dir / "triage.log").write_text(
        build_triage_log(triage), encoding="utf-8")

    # Summary to stdout.
    print(f"Labeled {len(labeled)} rows from {args.input}")
    print(f"  escalate (high/critical): {len(escalate)}")
    print(f"  triage (low/medium):      {len(triage)}")
    print()
    print("Severity breakdown:")
    for level in ("critical", "high", "medium", "low"):
        count = sum(1 for r in labeled if r["severity"] == level)
        print(f"  {level:<9} {count}")
    print()
    print(f"Outputs written to {args.output_dir}/")
    print(f"  escalation email body -> {args.output_dir / 'escalation_email.txt'}")
    print(f"  triage log            -> {args.output_dir / 'triage.log'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
