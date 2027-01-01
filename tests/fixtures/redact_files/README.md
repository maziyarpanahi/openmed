# Synthetic redaction line-ending fixtures

Every file in this directory is synthetic test data. It contains no real patient
information, identifiers, or clinical records.

`manifest.json` records each case's input file, expected output file, format,
document counts, span counts, and expected offset line numbers. The tests in
`tests/unit/cli/test_redact_files.py` compare the redacted output bytes exactly
because lone CR, CRLF, mixed endings, byte-order marks, and missing final
newlines must survive redaction unchanged.

The repository `.gitattributes` marks this directory as binary so Git does not
normalize the fixture line endings on checkout.
