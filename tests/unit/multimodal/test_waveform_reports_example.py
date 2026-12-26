"""Offline smoke test for the waveform reports example."""

import builtins

from examples.multimodal import waveform_reports


def test_example_reports_three_formats_without_opening_files(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("the example must not open files")

    monkeypatch.setattr(builtins, "open", refuse)
    waveform_reports.main()
    output = capsys.readouterr().out

    for heading in ("EDF:", "WFDB:", "aECG:", "EDF after review:"):
        assert heading in output
    assert '"checksums_verified": 1' in output
    assert '"review_required": false' in output
    for private in ("signal.dat", "synthetic 1", "20000101", "ECG II"):
        assert private not in output
