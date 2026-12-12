# Phase 2.1 privacy and redaction review

Date: 2026-12-02. No mailbox, CRM, or external account was connected. No real customer text was copied into this report, the tests, or the logs.

## What the code detects

`src/s1local/data/redact.py` replaces three patterns and then checks that none remain:

| Pattern | Token | What it actually matches |
| --- | --- | --- |
| Email | `[REDACTED_EMAIL]` | A typical `local@domain` token. |
| Phone | `[REDACTED_PHONE]` | A number with separators, optional country code, optional `(area)`. |
| Long number | `[REDACTED_NUMBER]` | 13 to 19 digits, spaces or hyphens allowed. Aimed at card-like strings. |

`import_conversation` runs that function on the message and on every context string before the example is appended. Context values that are not strings are rejected, so a nested object cannot skip the scan.

`assess` blocks a dataset if any of those three patterns is still in `input_text` or in the serialized context. That is a check, not a second redactor.

## What is not protected

The implementation does not detect, and this phase does not claim to protect:

- Personal names.
- Postal addresses, city names, or postal codes.
- Account numbers, order ids, and other short digit strings. Ten digits with no separators are not treated as a phone.
- Government ids, tax ids, passport numbers, and license numbers, unless they happen to be 13–19 digits.
- IP addresses, dates of birth, and medical details.
- Secrets written as words ("my password is ...").
- The same facts after they are split across lines or written in another script.

A name next to a redacted email is still a name. Redaction of the email does not make the sentence anonymous.

## Manual review checklist

Do this before `import_conversation`. If any box fails, do not import.

- The operator is allowed to store this conversation. If that is unclear, stop. Do not connect a mailbox to find out.
- The message is the wording the annotators should see. Do not add a guessed label into the text.
- Emails, separated phone numbers, and 13–19 digit numbers are gone, or the importer will replace them. Read the stored row and confirm the tokens, not the originals.
- Names, street addresses, account numbers, order numbers, and government ids are removed by hand.
- `explanation` on later annotation events does not repeat any of those values.
- `source_group` is an operator id such as `thread-01`. It is not the customer's name, email, or account number.
- The file is under `datasets/real/v0.1.0/`, origin `real`. Synthetic rows are rejected there.
- Nothing from the raw message is pasted into `reports/`, test files, or commit messages.

## Tests

An intake test stores `person@example.com` only long enough to show the saved text contains `[REDACTED_EMAIL]` and not the address. The committed real dataset has zero examples. The synthetic pilot has no contact details.
