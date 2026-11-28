# Changelog

## 0.2.2 - 2026-11-28

Re-release of 0.2.1 under a new number: PyPI had a deleted 0.2.1 upload and never accepts the same version twice. No code changes.

## 0.2.1 - 2026-11-27

Behaviour change: error paths now exit 2 and `compare` rejects a bad `--alpha`.

### Fixed
- `compare --alpha 1.5` (or any alpha outside 0..1, or `nan`) turned a clearly worse candidate into "candidate-better" with exit 0. It is now refused, exit 2.
- `gate` on a missing file, malformed JSON shape or malformed XML exited 1, the same code as "the gate failed". It now exits 2 with a one-line message.
- A directory given as the rounds file, a count too large for a float, and an unwritable `--markdown` path ended in a traceback. Each is now a one-line `passgate:` error, exit 2.
- A round missing `trials` or `passes` said `KeyError('trials')`; it now says `missing field 'trials'`.

## 0.2.0 - 2026-11-27

0.1.1 is on PyPI, but this repository never recorded that version (no tag, no version bump). These changes ship as 0.2.0.

### Fixed
- Counts must be whole numbers. `93.7`, JSON `true`, `"9e1"`, `"9_3"` and negative values now exit 2 instead of being silently converted by `int()`. Applies to JSON, CSV and `PASSES/TRIALS`.
- `compare` input errors now exit 2 (they used to exit 1, the same code as "not better").
- Build requires `setuptools>=77`, which the SPDX `license = "MIT"` field needs.
- The gate header says what the bound is: the lower bound of the two-sided 95% Wilson interval (~97.5% one-sided), not "95% confidence".

### Added
- `passgate gate rounds.xml`: reads JUnit XML, one round per testsuite. Skipped cases are not counted. A file with a DOCTYPE is refused.
- `passgate plan`: smallest round size that could clear the bar at an expected pass rate. The output states its assumptions; it is a planning estimate, not a power calculation.
- `passgate compare --paired cases.jsonl`: exact McNemar test for candidate and baseline run on the same cases.
- `--markdown PATH` on `gate` and `compare`: appends a markdown summary (for `$GITHUB_STEP_SUMMARY`).

### Changed
- Author and maintainer are Calas Automations Inc.
