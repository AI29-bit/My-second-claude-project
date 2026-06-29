# Feedback labeling

`label_feedback.py` reads a customer feedback CSV and labels every row with a
**sentiment**, a **topic**, and a **severity**, then splits the high/critical
rows out from the rest for triage.

## Usage

```bash
python label_feedback.py [--input data/feedback.csv] [--output-dir output]
```

## Inputs

- `data/feedback.csv` — source feedback with columns
  `id, date, name, email, channel, message`.

## Outputs (written to `output/`)

| File | Contents |
| --- | --- |
| `feedback_labeled.csv` | every row plus `sentiment`, `topic`, `severity` |
| `feedback_escalate.csv` | only `high` / `critical` rows (needs attention now) |
| `feedback_triage.csv` | everything `medium` / `low` |
| `escalation_email.txt` | escalation email body with a suggested reply per high/critical item |
| `triage.log` | plain-text log of the remaining lower-severity items |

The escalation email body is intended to be emailed to the support lead;
`triage.log` captures the rest for later review.

## Tests

```bash
python -m unittest test_label_feedback -v
```

## Labels

- **sentiment**: `positive` / `negative` / `neutral`, decided by the balance of
  positive vs. negative terms in the message.
- **topic**: the first matching category among billing, authentication,
  data loss, privacy/security, outage/reliability, performance, data accuracy,
  crash/bug, support, notifications, feature request, documentation, onboarding,
  usability/ux (falls back to `other`).
- **severity**: `critical` / `high` / `medium` / `low`, decided by ordered
  keyword rules (e.g. cross-tenant data exposure or data loss → `critical`,
  cannot log in / outage / failed payment → `high`).

The classifier is a transparent, keyword-driven set of rules — no external
services are called — so the reasoning behind each label is easy to audit and
tune in `label_feedback.py`.
