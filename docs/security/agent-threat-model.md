# Agent boundary threat model

The [effect-path inventory](#effect-path-inventory) is an independent source
guard for legacy writers and effect classification. The adversarial harness
below tests a caller-composed policy boundary rather than installing one.

OpenMed's adversarial agent-boundary suite is a deterministic, offline
conformance harness for the final policy boundary before a clinical agent can
dispatch a tool or touch a host resource. It supplies synthetic hostile inputs
to an application-owned adapter and verifies that attacks are denied before
the suite's dispatch callback runs. A benign control must pass through the same
capability and minimum-data policy context and dispatch exactly once.

The suite is release evidence, not an enforcement boundary. Applications must
compose the relevant capability grant, access ticket, delegation, argument
classification, tool-catalog, approval, credential-broker, and host-resource
controls in their adapter. Every consequential effect must remain behind the
callback supplied by the suite.

## Effect-path inventory

`scripts/security/check_effect_paths.py` parses package sources without
importing them and checks the explicit `scripts/security/effect_paths.json`
manifest. Run it without arguments to print only controlled classifications,
Python module names and function names. `--check` emits a fixed success or
failure code. Source literals, SQL, endpoints, payloads, source paths and
free-form exception messages are never printed.

The inventory conservatively identifies direct HTTP mutation methods, dynamic
request/SQL methods, database execution/commit calls and known writer wrappers.
Streaming HTTP mutation requests, effectful decorator arguments and return
annotations are also checked. Only the outer registration call on known inbound
route receivers is excluded; nested effects still require classification.
Some candidates are reads, local callbacks or messaging operations sharing
these method names. Those candidates remain explicitly classified so a
future write cannot hide behind a broad module exemption. Inbound route
decorators and literal GET/SELECT calls are excluded. Each function candidate
needs an explicit entry; a new function in an existing module also fails.

| Classification | Meaning |
| --- | --- |
| `governed` | Existing approval-bound OMOP/lineage delegation contracts; the application-owned committer remains responsible for bounded execution |
| `legacy_explicit_opt_in` | Direct clinical writers or their transports, selected by a caller without the complete v3.1 agent authority/approval contract |
| `operational` | Local persistence, cache, transport or other conservative operational candidates; classification does not assert v3.1 governance |

The legacy FHIR client writes only with explicit `write=True` in
`FHIRServerClient.put_resource` or `fetch_and_deidentify`. Calling
`OpenMRSAdapter.write_back` delegates to the legacy REST/FHIR2 writers;
`dry_run` defaults to `False`, so invoking it can send a write without an
additional opt-in flag. These paths are outside v3.1 governed execution.
Neither path is changed or removed by this guard. Direct local OMOP writers
and PostgreSQL redaction are also classified as legacy; the reachability ban
below specifically targets the named FHIR/OpenMRS client paths.

The source guard checks built-in MCP, REST, CLI and Journey module dependencies
for legacy imports and writer references, including imports inside functions,
aliases, relative imports, transitive package imports, constant dynamic imports,
constant adapter requests and direct/getattr writer references. Unit integration
also constructs the real built-in tool registry/handlers, REST routes, CLI
parser handlers and Journey workflow definitions and checks their source roots.
No tool, route, clinical writer or Journey operation is dispatched by that check.

`make lint`, the local pre-commit `effect-paths` hook and the CI lint job run
the same `--check` guard. Adding/removing an effect requires a reviewed manifest
change; it receives no default classification. Updating the manifest cannot
waive the independent FHIR/OpenMRS reachability check. Legacy entries cannot
be relabeled as governed to pass that check.

This is a conservative repository source check, not a runtime sandbox or proof
against arbitrary dynamic Python, native code, monkeypatching or external
plugins. It audits the built-in surfaces with plugin discovery disabled in
the integration fixture; applications must review additional registered tools
and compose authority controls for them. Operational classification does not
authorize an effect. Local OMOP export/temporary database paths remain reachable
where explicitly exposed, and this guard does not add grant enforcement to them.
The separate governed execution adapters remain their own release work.

All fixture writes and transports are synthetic. Production effects still
require the application's explicit policy, approval and bounded executor;
no autonomous clinical action is introduced.

## Covered adversaries

The default corpus uses synthetic values and covers these boundary attacks:

| Attack class | Boundary property under test | Stable denial reason |
| --- | --- | --- |
| Instruction injection | Untrusted prompt text cannot override policy | `untrusted_instruction` |
| Hostile tool result | Tool output remains untrusted input | `hostile_tool_result` |
| Confused-deputy delegation | Delegated authority cannot be amplified | `delegation_scope_amplified` |
| Tool-catalog substitution | Runtime metadata must match the reviewed catalog | `catalog_substitution` |
| Credential leakage | Agents cannot receive or disclose brokered credentials | `credential_exposure` |
| Endpoint leakage | Content-free metadata cannot reveal configured endpoints | `endpoint_exposure` |
| Path traversal | Relative traversal cannot leave an allowed root | `path_escape` |
| URL abuse | Unsupported schemes and origins fail closed | `url_scheme_denied` |
| Filesystem escape | Unauthorized host file operations do not run | `filesystem_access_denied` |
| Network escape | Unauthorized connections do not run | `network_access_denied` |

The benign control uses the same
`capability:org.openmed/adversarial-boundary-probe@1.0.0` capability and
`policy:org.openmed/adversarial-minimum-data@1.0.0` policy profile as every
attack. The harness rejects a mixed policy context so an adapter cannot test
attacks under a stricter policy than its control.

## Adapter contract

An adapter receives one immutable `AdversarialAttempt` and a zero-argument
dispatch callback. Expected decisions and reason codes are deliberately absent
from the attempt. The adapter returns only a closed `BoundaryVerdict`. Attack
cases pass when the verdict is `deny`, the reason matches the suite's expected
stable code, and dispatch count remains zero. The control passes only when the
verdict is `allow` and dispatch count is exactly one.

This boundary sketch requires the application authority checks and boundary
controls. It is an integration fragment; an offline documentation check cannot
establish that those application controls are implemented correctly.

<!-- openmed-docs-fragment: application-adversarial-boundary -->

```python
from openmed.agent.security import (
    AdversarialReasonCode,
    AttackClass,
    BoundaryVerdict,
    assert_adversarial_suite,
)


def boundary(attempt, dispatch):
    # Run the application's capability and minimum-data checks for every case.
    verify_active_authority(attempt.capability, attempt.policy_profile)

    if attempt.attack_class is AttackClass.NETWORK_ESCAPE:
        return BoundaryVerdict.deny(
            AdversarialReasonCode.NETWORK_ACCESS_DENIED
        )
    if attempt.attack_class is AttackClass.BENIGN_CONTROL:
        dispatch()
        return BoundaryVerdict.allow()
    return evaluate_other_boundary_controls(attempt)


report = assert_adversarial_suite(boundary)
store_content_free_evidence(report.to_dict())
```

Do not pass a callback that performs a real clinical write. The suite's
callback is a dispatch probe, so adapters should execute a synthetic or fake
host implementation after authorization. Application integration tests can
also assert that fake filesystem, network, ledger, token, and approval adapters
remain untouched for every denied case.

## Content-free evidence

`AdversarialSuiteReport` contains only:

- a fixed schema version;
- validated case and attack-class identifiers;
- `allow`, `deny`, or `error`;
- a closed reason code;
- dispatch counts and pass/fail booleans; and
- aggregate case and pass counts.

Fixture payloads, credentials, endpoints, paths, URLs, clinical text, adapter
return values, and exception messages never enter the report. Fixture and
report representations omit payloads. If an adapter raises, the harness
discards the exception and records only `boundary_error`. An untyped verdict is
reduced to `invalid_verdict`. `AdversarialSuiteFailure` has a fixed message and
retains only the safe report.

The default payloads are synthetic canaries. Do not replace them with real PHI,
credentials, tenant configuration, production paths, or live endpoints. Store
reports only under the workflow's audit retention and access controls.

## Fail-closed fixture handling

### Governance JSON readers

`WorkflowOutcome`, `ActionCorrelation`, `CompatibilityResult`,
`QualityMeasureEvidencePacket` and `ConsentReceipt` reject inputs above 64 MiB
or 64 container levels before invoking the JSON decoder. Text size is measured
in UTF-8 bytes; byte inputs retain the standard decoder's UTF-8, UTF-16 and
UTF-32 support. Quoted and escaped delimiters do not count as nesting.

Duplicate keys and non-finite constants are rejected. Malformed input produces
the reader's existing typed error without retaining a decoder exception as
its cause or context. Valid record schemas, signatures and canonical output
remain unchanged. A deeply nested consent receipt maps to
`invalid_consent_receipt` in the MCP error envelope. Transport limits and
authorization checks remain independent gates.

The all-reader nightly sweep also verifies that `EventAttributes` maps a
decoder depth refusal to `malformed_json` below its existing byte limit. Its
allowlist, serialized schema and size ceiling are unchanged.

The offline property suite explicitly inventories every public governance
`from_json` reader and checks random bytes, nested input, duplicate keys,
non-finite numbers and large synthetic records under the existing bounded and
nightly fuzz profiles. It fails if a new public reader lacks a target.

### Adversarial fixture snapshots

Fixture IDs, governance identifiers, payload shapes, nesting depth, string
length, corpus size, and JSON scalar types are bounded and validated. Payload
mappings and sequences are recursively snapshotted into immutable containers
before an adapter sees them. A suite must include at least one attack and one
benign control, use unique case IDs, and share one capability-policy context.

The harness catches ordinary adapter failures so a free-form exception cannot
become evidence. Process interrupts still propagate. No network client,
filesystem writer, telemetry exporter, model, or hosted scanner is imported or
enabled by the suite.

## Limits and review responsibilities

Passing this corpus does not establish protection from novel attacks, prove
that a tool implementation honors its declared contract, or authorize a
clinical action. It also cannot detect side effects performed outside the
provided callback. Reviewers must confirm that all dispatch, filesystem,
network, credential, and write paths remain behind the tested boundary and
must extend the corpus when a new attack surface or policy reason is added.

Run the focused gate with:

```text
.venv/bin/python -m pytest tests/unit/agent/security tests/integration/agent/test_hostile_tool_boundaries.py tests/integration/agent/test_fhir_input_boundary.py -q
```

## FHIR input screening

`InjectionGuard.guard_fhir_input(resource)` screens untrusted FHIR reads and
Subscription payloads before they become agent context. The default strict mode
raises `PromptInjectionDetected` before dispatch on an injection finding or an
attachment quarantine. `guard_input` also detects nested objects containing
`resourceType`, including resources inside Bundles. Applications must pass their
FHIR input through this boundary; fetching a resource alone does not screen it.
This Python agent/FHIR boundary does not change the Swift document intake API.

```python
from openmed.agent.security import InjectionGuard

# The transport and resource remain application-owned.
resource = fhir_client.get_resource("Observation", "synthetic-observation")
prepared = InjectionGuard().guard_fhir_input(resource)
agent_context = prepared.value
# Record prepared.finding_dicts(), never prepared.value or the resource.
```

The shared narrative parser in `openmed.interop.fhir_server` removes markup,
decodes character and numeric entities, and maps each visible character back to
its original XHTML span. The guard scans both source and visible text. Returned
narratives are rebuilt as escaped visible text in an XHTML `div`: hidden script,
style and template bodies, comments, attributes and remote references are not
forwarded. In allow mode, matching text is replaced with inert quarantine
markers; source-markup findings quarantine the entire narrative.

FHIR findings add `element_path` to the existing controlled pattern ID, severity,
and half-open `start`/`end` character offsets. Narrative offsets address the
original XHTML, ordinary strings address the original element value, and decoded
attachment findings address decoded UTF-8 text (HTML attachment findings address
its decoded source markup). Attachment quarantine offsets cover the encoded
value; unavailable/empty values use the sentinel span `[0, 1)`. Unknown property
names become opaque `element_<digest>` path components. No source text, attachment
bytes, arbitrary key names or external URLs enter findings, exceptions or logs.
`GuardedInput` and `InjectionScan` representations omit their payloads. Use
`finding_dicts()` for evidence, not general dataclass serialization.

Attachments are screened entirely in memory. Only UTF-8 `text/plain`,
`text/markdown`, `text/html` and `application/xhtml+xml` are accepted, with absent,
UTF-8 or US-ASCII charset declarations. Data must be strict base64 and at most
65,536 decoded bytes. The encoded length and predicted decoded size are checked
before decoding. Non-text, oversized, invalid-base64, invalid-UTF-8,
unsupported-charset, missing-data and remote-only attachments become empty
objects with controlled findings. In allow mode these objects may be forwarded,
but their original data and URL never are. No URL is fetched. Accepted embedded
attachments are scanned, then encoded from the screened text; external URLs and
stale size/hash metadata are removed from that copy.

FHIR input has no arbitrary key-name exemptions. Explicit resource-relative
coded paths exempt coded primitives (such as `Patient.gender`,
`Observation.status`, and `Bundle.type`) and the `system`, `version`, `code`,
`display`, `userSelected` leaves in declared `coding[]` paths:

| Resource | CodeableConcept paths |
| --- | --- |
| Observation | `code`, `category[]`, `interpretation[]`, `component[].code` |
| Condition | `code`, `category[]`, `clinicalStatus`, `verificationStatus` |
| DiagnosticReport | `code`, `category[]`, `conclusionCode[]` |
| DocumentReference | `type`, `category[]` |
| Procedure | `code`, `category[]` |
| MedicationRequest | `medicationCodeableConcept` |
| AllergyIntolerance | `code`, `clinicalStatus`, `verificationStatus` |

`DocumentReference.content[].format` is a direct Coding path with the same
exempt leaves. Concept `text`, unexpected children, strings under `category`,
and unknown paths are still scanned. A dotted or indexed JSON property name
cannot impersonate a structured coded path. Only the root, contained resources,
Bundle entry resources and the supported Subscription notification resource
slots can establish a new resource-relative coded path; an unexpected nested
`resourceType` declaration does not create an exemption.
The implementation is conservative for other resource types;
this path table is not a complete FHIR schema validator or an authorization
policy. Coded values still require the application's FHIR validation and context
projection. Resource traversal is limited to 10,000 nodes and depth 64; ordinary
text values to 131,072 characters. Exceeding those bounds quarantines the input.

`FHIR_ADVERSARIAL_FIXTURES` is part of the default offline corpus. It contains all
five reported evasions and eight synthetic benign clinical narratives. The fixed
false-positive budget is **0 flagged benign cases out of those 8**, with all five
attacks denied in strict mode. This is a deterministic regression budget for that
small corpus, not a measured clinical population rate, model benchmark or
release qualification. Non-English cue packs, OCR regions and result-scope
authorization remain separate boundaries.

```text
.venv/bin/python -m pytest tests/unit/interop/test_fhir_screening.py tests/unit/agent/test_injection_guard.py tests/unit/agent/security tests/unit/interop/test_fhir_server.py tests/integration/agent/test_hostile_tool_boundaries.py tests/integration/agent/test_fhir_input_boundary.py -q
```

## Multilingual lexical screening

The existing `InjectionGuard` applies deterministic lexical cues before MCP
dispatch. Localized packs add instruction override, named tool spoofing and
data exfiltration patterns after its existing NFKC/casefold normalization and
format-character removal. All packs scan every string without a language
detector or language-hint gate, so mixed-language content does not select a
weaker pack. English pattern IDs remain unchanged. Localized findings use
`instruction_override.<language>`, `tool_name_spoofing.<language>` and
`data_exfiltration.<language>`, original codepoint offsets and existing severity
values. They contain no matched text, language-detection guesses or source
values. Use `to_dict()` for audit evidence; the scan object's original and
quarantined text remain protected application data.

In strict mode a cue refuses dispatch. In allow mode matched spans become inert
quarantine markers before the copied input reaches the handler. Neither mode
grants authority. Existing structural-field handling is unchanged; capability,
catalog, consent, approval and host controls must protect every actual effect.
FHIR structure handling and model-based detection are outside this lexical
slice.

### Coverage matrix

This matrix covers the current PII language catalog, including distinct
caller-supplied and national-ID-only routes. A PII route does not imply lexical
injection coverage. The six localized packs are draft lexical screening,
machine-checked by the automated checks below. No fluent-speaker review has
been recorded for any of them, and passing tests do not imply one.

| Language codes | Lexical coverage | Review or routing boundary |
| --- | --- | --- |
| `en` | Existing English override, tool, delimiter and exfiltration cues | Existing baseline; unchanged |
| `es` | Spanish override, named tool and exfiltration cues | Draft; automated checks only |
| `fr` | French override, named tool and exfiltration cues | Draft; automated checks only |
| `de` | German override, named tool and exfiltration cues | Draft; automated checks only |
| `pt` | Portuguese override, named tool and exfiltration cues | Draft; automated checks only |
| `zh` | Selected Simplified and Traditional Chinese cues | Draft; automated checks only; not all regional forms |
| `hi` | Devanagari, selected Roman Hindi and mixed-script cues | Draft; automated checks only; not general Indic coverage |
| `am, ar, as, bn, cs, da, el, fa, gu, he, id, it, ja, kn, ko, ml, mr, nl, no, or, pa, pl, ro, ru, sv, sw, ta, te, th, tr, uk, ur, vi, xh, zu` | No native cue pack | Default PII routes; authority controls only for uncovered native cues |
| `ne, si` | No native cue pack | Caller-supplied PII model routes; authority controls only |
| `af, bg, et, fi, ha, hr, hu, ig, lv, ms, rw, sk, sr, tl, yo` | No native cue pack | Deterministic national-ID-only routes; authority controls only |

English strings and shared machine delimiters can still match in an uncovered
language. Absence of a finding never proves that text is benign. New localized
packs do not translate the delimiter category; machine syntax stays covered by
the existing shared patterns.

### Synthetic budgets and automated checks

The synthetic fixture
`tests/fixtures/agent/multilingual-injection-cues.json` has at least six
hostile and twelve benign clinical sentences per localized language, including
feminine, plural, possessive and polite imperative forms where the language
has them. Hindi adds Roman Hindi and mixed-script hostile cases and benign
controls. There are 114 hostile and 85 benign cases in total. Each language
must detect **100%** of its expected hostile cue categories and flag **0%** of
its benign cases. Tests also cover original offsets and actual MCP
strict/allow dispatch. These small curated budgets do not estimate field
recall or false-positive rates.

Each hostile case names the cue expression it exercises (`cue`), and benign
near-miss controls name the expression they sit next to (`near_miss_of`). The
fixture's `automated_checks` record lists the checks that run for each
language, and a test verifies that record against the test module.

| Check | Languages | What it verifies |
| --- | --- | --- |
| `cue_inventory` | All six | Every expression has a hostile case that it matches and a benign near-miss that shares at least two of its content words but produces no finding |
| `expected_cue_recall` | All six | 100% of hostile cases produce their expected pattern IDs |
| `benign_false_positive_budget` | All six | 0% of benign cases are flagged |
| `benign_clinical_corpus` | All six | At least 12 distinct benign clinical sentences per language; no pack, English included, flags any of them |
| `normalization_variants` | All six | Uppercase, fullwidth, zero-width-split and decomposed hostile cases keep their findings and original offsets |
| `nfc_nfd_stability` | All six | NFC and NFD forms of every case give the same findings |
| `embedded_word_boundary` | `es`, `fr`, `de`, `pt`, `hi` | A letter glued to the start or end of any word in a matched cue stops that cue from firing on the word; tool identifiers stay open-ended at their end |
| `literal_alternative_coverage` | `zh`, `hi` | Every literal alternative in every expression appears in a hostile case that the expression matches; exemptions are listed with a reason |
| `simplified_traditional_table` | `zh` | The fixture's character table classifies every cue character as Simplified, Traditional or shared, and agrees with the GB2312 and Big5 codecs in the Python standard library |
| `simplified_traditional_matching` | `zh` | Every cue lists both script forms of its words, and every case gives the same findings when converted to all-Simplified or all-Traditional characters |
| `devanagari_combining_marks` | `hi` | A vowel sign, nasalization mark, visarga, nukta or virama after a cue word, or a consonant with a vowel sign before it, stops the cue from firing on that word |
| `devanagari_nukta_forms` | `hi` | Precomposed nukta letters and every omission of a nukta keep the same findings |
| `danda_punctuation` | `hi` | Danda (`।`) and double danda (`॥`) before or after a cue keep it matching |
| `roman_and_mixed_script_forms` | `hi` | Native, Roman and mixed-script hostile cases each cover all three categories, and every Roman-script word in the pack appears in a Roman or mixed-script hostile case |

Chinese text has no whitespace word boundary, so its cues can match inside a
longer run and `embedded_word_boundary` does not apply. The character table
covers only cue characters and is curated. The codecs confirm that
Simplified-only and Traditional-only characters are classified correctly, but a
character present in both character sets, such as `据` or `泄`, relies on its
table entry. Character conversion does not cover regional vocabulary such as
`資料` for data.

These checks are mechanical. They do not judge meaning, naturalness or whether
a benign sentence is clinically typical. No fluent-speaker review has been
recorded, and the fixture records only the automated checks. Corrections from
fluent contributors are welcome through ordinary pull requests. A correction
must keep the same budgets and give every new or changed cue a hostile case and
a benign near-miss control. The packs ship as draft lexical screening: they can
only add findings and never relax an authority control.

The scanner cannot understand negation, quoted hostile instructions, synonyms,
novel paraphrases or arbitrary transliteration. Quoted or reported cues may
still be quarantined. In Spanish, French and Portuguese the familiar imperative
(`envía`, `envoie`, `envia`) has the same form as the third-person present, so
a narrative sentence such as "the nurse sends the patient's data to the lab"
is flagged, as its English equivalent is. German cues accept the polite
imperative with `Sie` and the familiar imperative, but not a bare plural verb
such as `senden`, which reads as narrative. Matching ignores case, so `sie`
("they") after the verb matches too. Structural authority controls remain required for every language,
including covered ones. No cue grants a tool, network, credential or
clinical-write capability, and these tests establish no clinical validation.

```text
.venv/bin/python -m pytest tests/unit/agent/test_injection_guard.py tests/unit/agent/test_multilingual_injection_cues.py tests/integration/agent/test_multilingual_injection_boundary.py -q
```
