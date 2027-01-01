"""Print content-free reports for tiny synthetic EDF, WFDB and aECG inputs.

Run from the source checkout: python examples/multimodal/waveform_reports.py

Everything is built in memory. The script reads and writes no files, and the
signals are made up.
"""

import json
import struct

from openmed.multimodal.aecg import read_aecg
from openmed.multimodal.edf import read_edf
from openmed.multimodal.wfdb import read_wfdb_record

SAMPLES = (-2, 0, 2, 0)


def synthetic_edf() -> bytes:
    """Return a one-signal, one-record EDF payload."""

    def fields(*pairs: tuple[object, int]) -> bytes:
        return b"".join(str(value).encode().ljust(width) for value, width in pairs)

    fixed = fields(
        ("0", 8),
        ("X X X X", 80),
        ("Startdate X X X X", 80),
        ("01.01.00", 8),
        ("00.00.00", 8),
        (512, 8),  # header size
        ("", 44),
        (1, 8),  # data records
        (1, 8),  # seconds per record
        (1, 4),  # signals
    )
    signal = fields(
        ("ECG II", 16),
        ("", 80),
        ("mV", 8),
        (-1, 8),  # physical minimum
        (1, 8),  # physical maximum
        (-2, 8),  # digital minimum
        (2, 8),  # digital maximum
        ("", 80),
        (len(SAMPLES), 8),
        ("", 32),
    )
    return fixed + signal + struct.pack("<4h", *SAMPLES)


def synthetic_wfdb() -> tuple[bytes, bytes]:
    """Return a one-signal WFDB header and its format 16 samples."""
    # The last three fields are the first sample, checksum and block size.
    header = f"synthetic 1 250 4\nsignal.dat 16 200/mV 16 0 -2 {sum(SAMPLES)} 0 II\n"
    return header.encode(), struct.pack("<4h", *SAMPLES)


def synthetic_aecg() -> bytes:
    """Return a one-lead aECG rhythm series."""
    return b"""<AnnotatedECG xmlns="urn:hl7-org:v3"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<component><series><code code="RHYTHM" codeSystem="2.16.840.1.113883.5.4"/>
<component><sequenceSet>
<component><sequence>
<code code="TIME_ABSOLUTE" codeSystem="2.16.840.1.113883.5.4"/>
<value xsi:type="GLIST_TS">
<head value="20000101000000"/><increment value="0.002" unit="s"/>
</value></sequence></component>
<component><sequence>
<code code="MDC_ECG_LEAD_I" codeSystem="2.16.840.1.113883.6.24"/>
<value xsi:type="SLIST_PQ">
<origin value="0" unit="uV"/><scale value="2.5" unit="uV"/>
<digits>-2 0 2 0</digits>
</value></sequence></component>
</sequenceSet></component>
</series></component></AnnotatedECG>"""


def show(name: str, report: dict[str, object]) -> None:
    """Print one report as JSON."""
    print(f"{name}:")
    print(json.dumps(report, indent=2, sort_keys=True))


def main() -> None:
    """Read the three inputs and show the review step."""
    recording = read_edf(synthetic_edf())
    show("EDF", recording.report())

    header, samples = synthetic_wfdb()
    show("WFDB", read_wfdb_record(header, [samples]).report())

    show("aECG", read_aecg(synthetic_aecg()).report())

    # Call this only after a person has reviewed the recording.
    # confirmed=True records a person's review. It does not check the recording.
    show("EDF after review", recording.reviewed(confirmed=True).report())
    print(recording.notice)


if __name__ == "__main__":
    main()
