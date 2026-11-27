import pytest

from passgate.cli import load_rounds

XML = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="adversarial" tests="5">
    <testcase name="a"/><testcase name="b"><failure/></testcase>
    <testcase name="c"><error/></testcase><testcase name="d"><skipped/></testcase>
    <testcase name="e"/>
  </testsuite>
  <testsuite name="regression"><testcase name="x"/><testcase name="y"/></testsuite>
</testsuites>
"""


def test_each_testsuite_is_a_round_skips_excluded(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text(XML)
    rounds = load_rounds(str(p))
    assert [(r.label, r.passes, r.trials) for r in rounds] == [
        ("adversarial", 2, 4), ("regression", 2, 2)]


def test_single_testsuite_root(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text('<testsuite name="s"><testcase name="a"/></testsuite>')
    assert [(r.passes, r.trials) for r in load_rounds(str(p))] == [(1, 1)]


def test_entities_refused(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text('<!DOCTYPE x [<!ENTITY a "b">]><testsuite/>')
    with pytest.raises(SystemExit, match="DOCTYPE"):
        load_rounds(str(p))


def test_bad_xml_is_one_line(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text("<testsuite")
    with pytest.raises(SystemExit, match="not valid XML"):
        load_rounds(str(p))


def test_empty_suite_refused(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text('<testsuite name="s"/>')
    with pytest.raises(SystemExit, match="no testcases"):
        load_rounds(str(p))
