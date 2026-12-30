# Score DICOM de-identification on MIDI-B

MIDI-B (the Medical Image De-Identification Benchmark) is a public set of DICOM
images that carry synthetic identifiers, together with an answer key of the
changes a de-identifier must make. OpenMed scores a copy that you downloaded.
It does not download, cache or bundle the images or the answer key.

The data is published by The Cancer Imaging Archive under CC BY 4.0:
<https://doi.org/10.7937/cf2p-aw56>.

## Run it

Install the `multimodal` extra, then point the loader at the image directory
and the SQLite answer key (`.db`). You can leave `answer_key` out when the
directory contains exactly one `.db` file.

```python
import json

from openmed.eval.datasets import load_midib, score_midib

dataset = load_midib("/data/midi-b/images", answer_key="/data/midi-b/answers.db")
report = score_midib(dataset)
print(json.dumps(report.to_dict(), indent=2))
```

By default `score_midib` runs `deidentify_dicom_headers`, which changes headers
only and leaves burned-in text in place. To score another configuration or
another tool, pass a function that reads the first path and writes the
de-identified copy to the second:

```python
from openmed.multimodal import (
    DicomHeaderDeidPolicy,
    deidentify_dicom_headers,
    redact_dicom_pixels,
)


def deidentify(source, output):
    redact_dicom_pixels(source, output_path=output)
    deidentify_dicom_headers(output, policy=DicomHeaderDeidPolicy(output_path=output))


report = score_midib(dataset, deidentify)
```

Each de-identified copy sits in a temporary directory while its checks run and
is deleted afterwards.

## What is counted

| Category | Answer-key actions | A check passes when |
| --- | --- | --- |
| `text_removed` | `text_removed` | no word of the listed text is left in the element |
| `date_shifted` | `date_shifted` | the original date is gone |
| `uid_changed` | `uid_changed` | the original UID is gone |
| `pixels_hidden` | `pixels_hidden` | the listed box has one flat color in every frame |
| `value_retained` | `tag_retained`, `text_retained`, `text_notnull`, `pixels_retained` | the element, its text or the pixel data survives |
| `mapping_consistent` | `uid_consistent`, `patid_consistent` | one original always gets the same replacement |

Every category reports four counts:

- `passed` and `failed` are the checks that were evaluated.
- `file_failed` holds the checks of files that could not be de-identified. The
  function raised, wrote no readable DICOM file, or the image named by the
  answer key is not in the directory. These checks lower `pass_rate`. Without
  this count, a tool could reach a perfect removal score by rejecting files.
- `unscored` holds checks that cannot be decided: the answer key names no text
  to look for, no installed decoder reads the pixels, or a UID refers to an
  object outside the directory. They do not affect `pass_rate`.

`files.failed_by_reason` gives the number of failed files as
`deidentifier_error`, `unreadable_output` or `missing_source`.

The report contains counts only. It has no element values, UIDs, file names or
pixel data, and an exception from the de-identifier is counted and discarded.
Python warnings and the `pydicom` log are off during a run, because they quote
element values.

## Differences from the official validator

The counts are not a substitute for the score of the
[MIDI validation script](https://github.com/CBIIT/MIDI_validation_script):

- That script runs OCR on each burned-in box. OpenMed needs no OCR model and
  instead requires a flat box, so a tool that blurs text fails here.
- That script reads UID and patient ID mapping files. OpenMed learns the
  mapping from the source and de-identified files.
- For a missing file, that script passes the removal checks. OpenMed reports
  them as `file_failed`.
