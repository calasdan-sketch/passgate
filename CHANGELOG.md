# Changelog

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
