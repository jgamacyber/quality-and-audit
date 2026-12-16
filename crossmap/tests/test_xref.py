from crossmap.data.xref import parse_xref


def idents(text):
    refs, bad = parse_xref(text)
    assert bad == []
    return [(r.norm, r.ident) for r in refs]


def test_prefix_inheritance():
    assert idents("CSF GV.OC-02 · GV.OC-03") == [("CSF2", "GV.OC-02"), ("CSF2", "GV.OC-03")]


def test_multiword_prefix_and_switch():
    assert idents("42001 A.6.2.6 · AI RMF MANAGE 2.4") == [("ISO42001", "A.6.2.6"), ("AIRMF", "MANAGE 2.4")]


def test_range_expansion():
    assert idents("27001 A.8.25–A.8.28") == [("ISO27001", f"A.8.{n}") for n in (25, 26, 27, 28)]
    assert idents("CIS 14.1–14.2") == [("CIS81", "14.1"), ("CIS81", "14.2")]


def test_longest_alias_wins():
    assert idents("SP 800-234 RA-5 · SI-4") == [("SP800234", "RA-5"), ("SP800234", "SI-4")]
    assert idents("ISO 31000 6.3.4") == [("ISO31000", "6.3.4")]


def test_enhancement_and_suffix_kept():
    assert idents("800-53 IA-2(2)") == [("SP80053", "IA-2(2)")]
    assert idents("27090 5.2 b") == [("ISO27090", "5.2 b")]


def test_norm_level_reference():
    assert idents("27701") == [("ISO27701", "*")]


def test_unprefixed_first_segment_is_reported():
    refs, bad = parse_xref("GV.OC-01")
    assert refs == [] and bad == ["GV.OC-01"]
