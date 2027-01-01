# Local Secret Detection

`openmed.core.secrets` provides a deterministic local pass for credentials and
secret tokens that may appear in agent traces, HTTP headers, configuration
payloads, or environment-style text. It complements PII detection; it does not
replace credential rotation, provider validation, or a compliance review.

## Use the detector

```python
from openmed.core.secrets import detect_secrets

trace = "Authorization: Bearer " + "A" * 24
findings = detect_secrets(trace)

for finding in findings:
    print(finding.to_dict())
```

Each finding contains only:

```text
category     Stable category such as authorization_header or private_key
offset       Half-open character offsets into the input: [start, end]
fingerprint  One-way sha256:<digest> value for local deduplication
```

The matched value is not retained in `SecretFinding`, `to_dict()`, or its
representation. The detector does not log input text, make a network request,
or call a provider. Offsets refer to Python character positions in the exact
string passed to the scan.

## Redact PII and secrets in one pass

`openmed.redact` runs PII de-identification and the secret detector over the
same text and returns one redacted string with one merged span set, so callers
do not reconcile two passes with two offset systems.

```python
import openmed

result = openmed.redact(
    "Rowan Example pasted GITHUB_TOKEN=" + "gh" + "p_" + "Z" * 36,
    method="mask",
)
print(result.text)    # "[NAME] pasted GITHUB_TOKEN=[ACCESS_TOKEN]"
print(result.report)  # labels, offsets, detectors and counts only
```

Each span carries a label, half-open offsets into the input, the detector that
won it (`pii` or `secrets`), and the replacement length. `result.report` adds
counts by label, by detector and by secret category, and never contains source
or replacement text. `repr(result)` omits the redacted text as well.

Overlaps between the two detectors resolve deterministically:

- a secret finding wins over a PII span with a credential label such as
  `API_KEY`, `PASSWORD`, or `PIN`, so the span is labelled from the secret
  detector;
- otherwise the longer span wins, then the secret detector, then the higher
  confidence and the earlier start;
- the merged span covers every character that either detector flagged, so a
  losing span never leaves part of a credential in clear.

PII spans use the replacement the PII pipeline produced for `method`. Secret
spans are masked with a category placeholder such as `[ACCESS_TOKEN]`, or
removed with `method="remove"`. Surrogate and hash methods apply to PII only:
a fake credential is never useful and a hash of a credential lets anyone with
a guess confirm it.

Pass `pii=False` to redact secrets without loading a model; that path is local,
deterministic, and works with networking disabled. Pass `secrets=False` for a
PII-only run with the same result shape.

## Covered high-confidence shapes

- `authorization`, `proxy-authorization`, and common API/auth headers;
- JWT-like values and recognizable GitHub, GitLab, Slack, Hugging Face, npm,
  PyPI, Google, Stripe, SendGrid, DigitalOcean, and cloud access-key shapes;
- Slack incoming-webhook URLs, covered in full because the path is the secret;
- PEM and PGP private-key blocks; an unmatched `BEGIN` marker fails closed by
  covering the remaining input so truncated key material is not left exposed;
- parameterized AWS Signature Version 4, Digest, and Signature authorization
  values;
- values of secret-named URL query parameters such as `api_key`, `access_token`,
  and `token`, with offsets and fingerprints based on the original encoded value;
- passwords embedded in URL userinfo such as `postgresql://user:password@host/db`
  or `redis://:password@host` (category `url_credential`); only the password
  segment is reported, and URLs without a password are ignored;
- secret-looking values assigned to names such as `API_KEY`, `ACCESS_TOKEN`,
  `PASSWORD`, `DATABASE_URL`, `PRIVATE_KEY`, and `CLIENT_SECRET`;
- home-directory paths such as `/Users/<name>/...`, `/home/<name>/...`, and
  `C:\Users\<name>\...`. Only the account-name segment is reported, so the
  rest of the path stays readable; generic or placeholder names such as
  `user`, `runner`, `shared`, `$USER`, and `%USERNAME%` are ignored, as are
  host-like segments inside URLs.
- the same names and headers as quoted keys in JSON, Python dictionaries, and
  YAML, such as `{"api_key": "..."}` and `{"Authorization": "Bearer ..."}`;
- headers inside a quoted shell argument, such as
  `curl -H "Authorization: Bearer ..."`.

Offsets exclude the surrounding quotes and the authorization scheme, so the same
value has the same fingerprint in a JSON body, a shell command, and an
`API_KEY=...` assignment.

Explicit placeholders such as `<TOKEN>`, `your-api-key`, `replace-me`, and
runtime references such as `${TOKEN}` are ignored to keep documentation and
configuration examples from becoming findings. High-entropy text without a
recognized shape or secret-name context is also ignored deliberately.

Private-key boundaries are scanned in a single pass, token patterns have
explicit length bounds, and overlap resolution checks only the neighboring
selected spans found by binary search. These choices avoid regex backtracking
and pairwise overlap comparisons on malformed or adversarial trace input.

## Safe handling

Use the category, offsets, and fingerprint in reports or deduplication records.
Do not reconstruct or log the sensitive slice from the source text. Findings are
not proof that a credential is active, and a missed or malformed credential must
still be handled through the deployment's normal secret-management process.
