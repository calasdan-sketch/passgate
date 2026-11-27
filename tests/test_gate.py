"""Gate logic and CLI tests."""
import json

import pytest

from passgate import Round, evaluate_rounds, compare
from passgate.cli import main


def rounds(*ratios, label=""):
    return [Round(passes=k, trials=n, label=f"{label}{i+1}") for i, (k, n) in enumerate(ratios)]


def test_strong_candidate_passes():
    # wilson_lower(93, 100, 0.95) ~= 0.863 -> clears 0.85 on every round
    result = evaluate_rounds(rounds((93, 100), (95, 100), (92, 100)), threshold=0.85)
    assert result.passed, str(result)


def test_flaky_candidate_fails_even_with_high_average():
    # average pass rate 89%, but one weak round kills the run — the pass^N property
    result = evaluate_rounds(rounds((99, 100), (99, 100), (70, 100)), threshold=0.85)
    assert not result.passed
    assert not result.rounds[2].meets


def test_threshold_too_high_for_sample_size():
    # 93/100 is genuinely good but 100 trials cannot certify >= 0.9 at 95%
    assert not evaluate_rounds(rounds((93, 100)), threshold=0.9).passed
    # ... while 1000 trials with the same rate can
    assert evaluate_rounds(rounds((930, 1000)), threshold=0.9).passed


def test_min_rounds_enforced():
    result = evaluate_rounds(rounds((95, 100)), threshold=0.85, min_rounds=3)
    assert not result.passed
    assert "min 3" in str(result)


def test_round_validation():
    with pytest.raises(ValueError):
        Round(trials=0, passes=0)
    with pytest.raises(ValueError):
        Round(trials=10, passes=11)
    with pytest.raises(ValueError):
        evaluate_rounds([], threshold=1.5)


def test_report_str_and_dict():
    result = evaluate_rounds(rounds((99, 100), (70, 100), label="r"), threshold=0.85)
    text = str(result)
    assert "verdict: FAIL" in text and "r2" in text
    data = result.as_dict()
    assert data["passed"] is False and len(data["rounds"]) == 2


def test_compare_candidate_better():
    cmp_ = compare(rounds((93, 100)), rounds((85, 100)), alpha=0.05)
    assert cmp_.verdict == "candidate-better"
    assert cmp_.better and cmp_.p_one_sided < 0.05
    assert 0.0 < cmp_.fisher_p < 0.2  # exact test is stricter than the z-test


def test_compare_inconclusive_on_tiny_samples():
    cmp_ = compare(rounds((3, 3)), rounds((2, 3)), alpha=0.05)
    assert cmp_.verdict == "inconclusive"


def test_cli_gate_json_pass(tmp_path, capsys):
    f = tmp_path / "rounds.json"
    f.write_text(json.dumps([{"trials": 100, "passes": 93}] * 3), encoding="utf-8")
    code = main(["gate", str(f), "--threshold", "0.85", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["passed"] is True


def test_cli_gate_csv_fail(tmp_path, capsys):
    f = tmp_path / "rounds.csv"
    f.write_text("trials,passes\n100,70\n100,99\n", encoding="utf-8")
    assert main(["gate", str(f), "--threshold", "0.85"]) == 1
    assert "verdict: FAIL" in capsys.readouterr().out


def test_cli_pairs_format(tmp_path, capsys):
    f = tmp_path / "rounds.json"
    f.write_text(json.dumps([[99, 100], [98, 100]]), encoding="utf-8")
    assert main(["gate", str(f), "--threshold", "0.9", "--min-rounds", "2"]) == 0


def test_cli_compare(capsys):
    code = main(["compare", "--candidate", "93/100", "--baseline", "85/100"])
    assert code == 0
    assert "candidate-better" in capsys.readouterr().out


def test_cli_missing_file(capsys):
    # exit 2, not 1: 1 means "the gate failed", and CI must tell them apart
    assert main(["gate", "no-such-file.json"]) == 2
    assert "not found" in capsys.readouterr().err


def test_compare_baseline_better_is_reported():
    cmp_ = compare([Round(100, 70)], [Round(100, 95)])
    assert cmp_.verdict == "baseline-better"
    assert not cmp_.better


def test_cli_gate_missing_field_exits_2(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text('[{"trials": 5}]')
    assert main(["gate", str(p)]) == 2


@pytest.mark.parametrize("bad", [93.7, True, "9e1", -1, "-1", " 93", "9_3", None])
def test_cli_gate_rejects_non_integer_counts(tmp_path, capsys, bad):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([{"trials": 100, "passes": bad}]))
    assert main(["gate", str(p)]) == 2
    assert "whole number" in capsys.readouterr().err


@pytest.mark.parametrize("ok", [93, "93"])
def test_cli_gate_accepts_integer_counts(tmp_path, ok):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([{"trials": 100, "passes": ok}]))
    assert main(["gate", str(p), "--threshold", "0.85"]) == 0


def test_cli_gate_csv_rejects_decimal(tmp_path):
    f = tmp_path / "rounds.csv"
    f.write_text("trials,passes\n100,93.7\n", encoding="utf-8")
    assert main(["gate", str(f)]) == 2


def test_cli_gate_pairs_reject_float(tmp_path):
    f = tmp_path / "rounds.json"
    f.write_text(json.dumps([[93.7, 100]]), encoding="utf-8")
    assert main(["gate", str(f)]) == 2


@pytest.mark.parametrize("bad", ["93.7/100", "true/100", "9_3/100", "-1/100", "93"])
def test_cli_compare_rejects_bad_ratio(capsys, bad):
    assert main(["compare", f"--candidate={bad}", "--baseline", "85/100"]) == 2
    assert "passgate:" in capsys.readouterr().err


def test_header_states_two_sided_bound_honestly():
    head = str(evaluate_rounds(rounds((95, 100)), threshold=0.85, min_rounds=3)).splitlines()[0]
    assert "lower bound of the two-sided 95% Wilson interval" in head
    assert "~97.5% one-sided" in head and "min 3 rounds" in head


def test_cli_plan_states_assumptions(capsys):
    assert main(["plan", "--threshold", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "35 trials per round" in out
    assert "planning estimate, not a power calculation" in out
    assert "exactly floor(" in out


def test_cli_plan_json_and_unreachable(capsys):
    assert main(["plan", "--threshold", "0.9", "--expected-rate", "0.95", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["trials"] > 35 and data["assumptions"]
    assert main(["plan", "--threshold", "0.9", "--expected-rate", "0.85"]) == 2
    assert "expected rate" in capsys.readouterr().err


def _pairs(tmp_path, rows):
    f = tmp_path / "cases.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(f)


def _cases(b, c, both=0, neither=0):
    spec = [(True, False)] * b + [(False, True)] * c + [(True, True)] * both + [(False, False)] * neither
    return [{"id": i, "candidate": x, "baseline": y} for i, (x, y) in enumerate(spec)]


def test_cli_compare_paired_candidate_better(tmp_path, capsys):
    code = main(["compare", "--paired", _pairs(tmp_path, _cases(15, 3, both=40)), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["verdict"] == "candidate-better"
    assert (out["b"], out["c"], out["discordant"]) == (15, 3, 18)
    assert out["p_one_sided"] == pytest.approx(988 / 2**18, abs=1e-6)


def test_cli_compare_paired_tie_and_empty_inconclusive(tmp_path, capsys):
    assert main(["compare", "--paired", _pairs(tmp_path, _cases(5, 5))]) == 1
    assert "inconclusive" in capsys.readouterr().out
    assert main(["compare", "--paired", _pairs(tmp_path, _cases(0, 0, both=9, neither=1))]) == 1
    assert "inconclusive" in capsys.readouterr().out


def test_cli_compare_paired_baseline_better(tmp_path, capsys):
    assert main(["compare", "--paired", _pairs(tmp_path, _cases(3, 15))]) == 1
    assert "baseline-better" in capsys.readouterr().out


@pytest.mark.parametrize("rows", [
    [{"id": 1, "candidate": True, "baseline": False}, {"id": 1, "candidate": True, "baseline": True}],
    [{"id": 1, "candidate": 1, "baseline": False}],
    [{"id": 1, "candidate": True}],
])
def test_cli_compare_paired_bad_input_exits_2(tmp_path, capsys, rows):
    assert main(["compare", "--paired", _pairs(tmp_path, rows)]) == 2
    assert "passgate:" in capsys.readouterr().err


def test_cli_compare_paired_excludes_ratios(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["compare", "--paired", _pairs(tmp_path, _cases(1, 0)), "--candidate", "9/10"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(["compare", "--candidate", "9/10"])
    assert e.value.code == 2


GATE_MD = """### passgate gate: FAIL

Bar: Wilson-lower >= 0.850 (lower bound of the two-sided 95% Wilson interval, ~97.5% one-sided); min 2 rounds.

| Round | Passes/Trials | Rate | Wilson lower | Result |
|---|---|---|---|---|
| round 1 | 99/100 | 0.990 | 0.946 | PASS |
| round 2 | 70/100 | 0.700 | 0.604 | FAIL |

**Verdict: FAIL**

"""


def test_cli_gate_markdown_appends(tmp_path):
    f = tmp_path / "rounds.json"
    f.write_text(json.dumps([[99, 100], [70, 100]]), encoding="utf-8")
    md = tmp_path / "summary.md"
    md.write_text("existing\n", encoding="utf-8")
    assert main(["gate", str(f), "--threshold", "0.85", "--min-rounds", "2", "--markdown", str(md)]) == 1
    assert md.read_text(encoding="utf-8") == "existing\n" + GATE_MD
    main(["gate", str(f), "--threshold", "0.85", "--min-rounds", "2", "--markdown", str(md)])
    assert md.read_text(encoding="utf-8") == "existing\n" + GATE_MD + GATE_MD


def test_cli_compare_markdown(tmp_path):
    md = tmp_path / "summary.md"
    assert main(["compare", "--paired", _pairs(tmp_path, _cases(15, 3)), "--markdown", str(md)]) == 0
    assert md.read_text(encoding="utf-8") == (
        "### passgate compare: candidate-better\n\n"
        "| Field | Value |\n|---|---|\n"
        "| test | mcnemar-exact |\n| b | 15 |\n| c | 3 |\n| discordant | 18 |\n"
        "| p_one_sided | 0.003769 |\n| alpha | 0.05 |\n| verdict | candidate-better |\n\n"
    )
    md2 = tmp_path / "pooled.md"
    main(["compare", "--candidate", "93/100", "--baseline", "85/100", "--markdown", str(md2)])
    assert md2.read_text(encoding="utf-8").startswith("### passgate compare: candidate-better\n")


@pytest.mark.parametrize("alpha", ["1.5", "1", "0", "-0.1", "nan"])
def test_cli_compare_rejects_alpha_outside_0_1(capsys, alpha):
    # alpha 1.5 used to turn a clearly worse candidate into "candidate-better", exit 0
    code = main(["compare", "--candidate", "80/100", "--baseline", "90/100",
                 f"--alpha={alpha}"])
    assert code == 2
    assert "alpha" in capsys.readouterr().err


def test_cli_gate_malformed_files_exit_2_not_1(tmp_path, capsys):
    shape = tmp_path / "s.json"
    shape.write_text('{"a": 1}')
    assert main(["gate", str(shape)]) == 2
    xml = tmp_path / "r.xml"
    xml.write_text("<testsuite")
    assert main(["gate", str(xml)]) == 2


def test_cli_gate_directory_is_clean_error(tmp_path, capsys):
    assert main(["gate", str(tmp_path)]) == 2
    assert "passgate:" in capsys.readouterr().err


def test_cli_gate_huge_count_is_clean_error(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text('[{"trials": 1' + "0" * 400 + ', "passes": 5}]')
    assert main(["gate", str(p)]) == 2


def test_cli_missing_field_message_names_the_field(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text('[{"trials": 5}]')
    assert main(["gate", str(p)]) == 2
    err = capsys.readouterr().err
    assert "passes" in err and "KeyError" not in err


def test_cli_markdown_unwritable_is_clean_error(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text('[{"trials": 100, "passes": 100}]')
    assert main(["gate", str(p), "--markdown", str(tmp_path / "no" / "dir" / "x.md")]) == 2
    assert "passgate:" in capsys.readouterr().err
