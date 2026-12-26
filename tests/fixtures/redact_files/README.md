# Line-ending fixtures for `openmed redact-files`

All content in this directory is synthetic. `MRN-0000001` is a made-up token,
not a real record number.

Each case in `manifest.json` names an input file and the exact bytes expected
after every token is replaced with `[ID]`. `documents` and `redacted_documents`
are the expected counts, and `lines` lists the line number reported for each
redacted span.

Line endings are part of the test data. `.gitattributes` turns off
normalization for the input and expected files, so edit them in binary mode.
