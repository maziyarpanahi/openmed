# Fixed-option decision API

OpenMed provides one versioned contract for choosing among caller-supplied
options, ordering them, selecting multiple labels, or returning a bounded
scalar. The same request and result shapes are available through Python,
`POST /v1/decisions`, the typed REST clients, and the `openmed_decide` MCP tool.

This API is deliberately closed-world: options are data, never instructions,
and no result authorizes diagnosis, treatment, enrollment, outreach, ordering,
or another autonomous clinical action. Every result requires human review.

## Modes and abstention

| Mode | Input shape | Successful output |
| --- | --- | --- |
| `fixed_choice` | Two to 64 options | One `choice`, all `option_scores`, and a stable `ranking` |
| `boolean_choice` | Exactly two caller-defined options | One `choice`; labels are not forced to `true` and `false` |
| `ordered_preference` | Two to 64 options | One `choice` plus a full stable `ranking` |
| `multi_label` | Two to 64 options | Zero or more thresholded `choices` plus a ranking |
| `scalar_score` | No options; optional ordered `levels` | One number in the inclusive range 0 through 1, plus an `expected_level` when levels are declared |
| `question_set` | Up to 32 named `questions` over one input | One result per question in `questions` |

Abstention is a result state, not a fabricated option. A request returns
`state: abstained` when confidence or margin does not satisfy its calibration
profile. Unsupported modes, missing calibration profiles, policy denial,
backend conflicts, timeouts, and backend failures remain distinct typed states.

The result always includes the backend identity and revision, calibration ID
and version, warnings, access-policy decision, schema version, compatibility
policy, and `autonomous_action: false`. Failed, denied, unsupported, or
abstained results never carry an apparent successful choice.

## Python

```python
from openmed.structured import DecisionRequest, decide

request = DecisionRequest(
    mode="fixed_choice",
    input_text="Synthetic review priority is urgent.",
    options=("urgent", "routine"),
)
result = decide(request)

if result.state.value == "success":
    print(result.choice, result.confidence)
else:
    print(result.state.value, result.code)
```

The dependency-free deterministic backend is conservative and intended for
tests, explicit lexical decisions, and offline fallback. Applications can
inject an `EncoderDecisionBackend`, `CrossEncoderDecisionBackend`, or
`SpecialistDecisionBackend`. Learned adapters record the declared weight license for the selected revision and preserve the configured model ID, immutable revision, runtime,
and calibration identity in every result.

## GLiClass v4 backend

`openmed.structured.decision_gliclass` provides an encoder backend for
`knowledgator/gliclass-v4-edge` (Apache-2.0, 0.4B DeBERTa-v3 uni-encoder). It
scores every option of a request in one forward pass, with an optional
instruction prompt and few-shot examples, and reads the model's learned
calibrator.

| Runtime | Install | Artifact |
| --- | --- | --- |
| `torch` | `pip install "openmed[gliclass]"` | `model.safetensors` through `gliclass` 0.1.21 |
| `onnx` | `pip install "openmed[onnx-runtime]"` | `onnx/model_q8.onnx` on the CPU execution provider |

`gliclass` requires `transformers>=5` and scikit-learn, so the `gliclass`
extra is kept out of the base install. It cannot be combined with the
`scispacy` extra, which caps NumPy below 2. When an extra is missing,
`from_pretrained` raises `MissingDependencyError` with the install command.

```python
from openmed.structured import DecisionRequest
from openmed.structured.decision_gliclass import (
    GLiClassDecisionBackend,
    decide_with_gliclass,
)

backend = GLiClassDecisionBackend.from_pretrained(
    runtime="onnx",  # or "torch"
    prompt="How urgent is the follow-up?",
)
result = decide_with_gliclass(
    DecisionRequest(
        mode="fixed_choice",
        input_text="Synthetic referral note: the follow-up is a routine annual check.",
        options=("urgent", "routine"),
    ),
    backend=backend,
)
print(result.state.value, result.ranking[0])
print(result.extensions["gliclass"]["scores"])
```

Each mode maps to GLiClass labels and a `classification_type`:

| Mode | Labels | `classification_type` | Scores |
| --- | --- | --- | --- |
| `fixed_choice`, `boolean_choice`, `ordered_preference` | request options | `single-label` | Softmax over the options |
| `multi_label` | request options | `multi-label` | Independent sigmoid per option; the profile threshold selects `choices` |
| `scalar_score` | backend `score_levels`, lowest first | `single-label` | Expected level scaled to 0 through 1; confidence is the most likely level's probability |

Decision requests at schema 1.0.0 carry no per-question instructions, so the
instruction prompt, few-shot examples (`GLiClassExample` or
`{"text": ..., "labels": [...]}`) and score levels are backend settings.
`backend.with_instructions(prompt)` returns a backend for another question that
reuses the loaded model. These values are never logged or returned; results
carry a `prompt_digest` instead.

Calibrated scores drive the decision and its abstention. `decide_with_gliclass`
also adds `extensions["gliclass"]` to `success` and `abstained` results:
calibrated `scores`, uncalibrated `initial_scores`, `classification_type`,
`label_count`, `token_count`, `prompt_digest` and `example_count`. The torch
path reports `initial_scores`. The `onnx/model_q8.onnx` graph only emits
calibrated logits, so on that path `initial_scores` is `null` and
`initial_scores_available` is `false`. Plain `decide(request, backend=backend)` returns the same decision
without the extension.

Model files are downloaded once at a pinned revision, and only the files the
runtime needs: the fp32 ONNX graph is never fetched. Pass `local_dir=` to use a
pre-downloaded copy; the path is not recorded in the backend identity. Scoring
makes no network calls. Inputs that would be truncated at `max_length` tokens
(2,048 by default) return `unsupported` instead of a decision, as do requests
whose text or options contain GLiClass control tokens such as `<<SEP>>`.

The int8 graph keeps the torch model's top option on the synthetic fixtures in
`tests/integration/test_gliclass_decision_onnx.py`, but its probabilities are
flatter (for example 0.69 rather than 1.00 for the leading option), so it
abstains more often under the default profile. Fit a calibration profile for
each runtime on frozen, operator-owned slices before relying on its success
rate. The opt-in check downloads about 1.5 GB:

```bash
OPENMED_RUN_GLICLASS_V4_TEST=1 python -m pytest \
  tests/integration/test_gliclass_decision_onnx.py -m "integration and slow"
```

## REST and typed clients

```bash
curl --request POST http://127.0.0.1:8080/v1/decisions \
  --header 'Content-Type: application/json' \
  --data '{
    "mode": "fixed_choice",
    "input_text": "Synthetic review priority is urgent.",
    "options": ["urgent", "routine"]
  }'
```

Python clients can pass either a `DecisionRequest` or a matching mapping:

```python
from openmed.service.client import OpenMedClient
from openmed.structured import DecisionRequest

with OpenMedClient("http://127.0.0.1:8080") as client:
    result = client.decision(
        DecisionRequest(
            mode="boolean_choice",
            input_text="Synthetic eligibility flag is yes.",
            options=("no", "yes"),
        )
    )
```

TypeScript uses `client.decision(request)`. Go uses
`client.Decision(ctx, openmed.FixedOptionDecisionRequest{...})`. Both clients
expose the typed result and all non-success states without remapping them to
success.

### One route, two request shapes

`POST /v1/decisions` also accepts the text-only OpenAI-compatible Decisions
body, so a client written for that API, or another OpenMed service reached
through `DecisionServerBackend(protocol="openai_decisions")`, can call the
route unchanged. The service picks the shape from keys that only one shape
defines and answers in the shape it received:

| Body | Recognised by | Response |
| --- | --- | --- |
| OpenMed request | `mode` or `input_text` | the OpenMed result |
| OpenAI-compatible Decisions | `model` or `input` | `model`, `answers` and an `openmed` review object |

`questions` exists in both shapes and does not decide anything. A body is
classified by any one of its shape's keys, so a body missing a required key
still gets that shape's own validation error. These bodies are refused with
HTTP 422 before any backend runs, and the error never echoes the body:

| Body | Code | `details.reason` |
| --- | --- | --- |
| keys of both shapes | `decision_request_ambiguous` | `both_shapes` |
| keys of neither shape | `decision_request_ambiguous` | `no_shape` |
| OpenAI-compatible body with `media` | `decision_media_unsupported` | `media_unsupported` |
| OpenAI-compatible `model` other than the served backend's `model_id` | `model_not_served` | none |

The OpenAI-compatible body carries no OpenMed policy fields, so the service
applies the defaults: namespace `default`, purpose `care_review`, the default
calibration profile, a 5,000 ms timeout and the 8,192-character input bound.
Both shapes use the same `decisions:write` scope, request-body limit, access
policy, backend and calibration profiles. The service never answers with a
different model than the one named in `model`. Each answer follows the
question order; a question that did not succeed carries `null` selections plus
its OpenMed `state` and `code`. The `openmed` object repeats the result's
`state`, `code`, `warnings`, `review`, `advisory`, `autonomous_action`,
`calibration`, `backend`, `access`, `schema_version` and
`compatibility_policy`, so the review requirement survives the conversion.

```bash
curl --request POST http://127.0.0.1:8080/v1/decisions \
  --header 'Content-Type: application/json' \
  --data '{
    "model": "openmed/deterministic-fixed-option",
    "input": "Synthetic review priority is urgent.",
    "questions": [{"type": "predicate", "name": "urgent"}]
  }'
```

The typed clients keep one method per shape: Python
`client.openai_decisions(body)`, TypeScript `client.openaiDecisions(body)` and
Go `client.OpenAIDecisions(ctx, openmed.OpenAIDecisionsRequest{...})`. The
canonical JSON Schemas are `openai_decisions_request_schema()` and
`openai_decisions_response_schema()` in
`openmed.structured.decision_interop`, committed as
`decision_openai_request.schema.json` and
`decision_openai_response.schema.json`. The OpenAPI request body lists both
shapes under `oneOf`. The shared exchanges in
`tests/fixtures/service/decision-negotiation-v1.json` are replayed by the live
service and by the Python, TypeScript and Go clients.

## Question sets and score levels

Schema `1.1.0` adds optional fields only. A request can name one question with
`question_id`, word it with `instructions`, describe options with
`option_descriptions` (aligned with `options`, `null` for no description), and
declare ordered `scalar_score` `levels`, lowest first. `mode: question_set`
scores up to 32 named questions against one input, each with its own mode,
options, descriptions, instructions, and levels. `input_format: json` declares
the input as a JSON object or array, and `max_input_chars` raises the input
bound up to 131,072 characters.

```python
from openmed.structured import DecisionRequest, decide

request = DecisionRequest.from_dict(
    {
        "mode": "question_set",
        "input_text": "Synthetic review priority is urgent; severity is high.",
        "questions": [
            {
                "question_id": "priority",
                "mode": "fixed_choice",
                "options": ["urgent", "routine"],
                "option_descriptions": ["Same-day synthetic review", None],
                "instructions": "Which review priority applies?",
            },
            {
                "question_id": "severity",
                "mode": "scalar_score",
                "levels": ["Low", "Medium", "High"],
            },
        ],
    }
)
result = decide(request)
for question in result.questions:
    print(question.question_id, question.state.value, question.code)
```

All questions share one access decision and calibration profile. Each question
is then scored, calibrated, and abstains on its own, so one abstaining or
failing question never hides the others. The top-level `state` is `success`
when every question succeeds, the shared state when all questions agree, and
`partial` otherwise; read each entry of `questions` for its own state and
code. A backend that implements `score_questions` scores the whole set in one
call; any other backend receives one single-question request per question.

Instructions and option descriptions require a request-aware backend that
reads the complete `DecisionRequest`. The built-in lexical fallback and legacy
three-argument scorers return `unsupported` for that context instead of
silently ignoring it. The GLiClass adapter in this release keeps prompts,
examples and score levels as backend settings and refuses per-request
overrides; `decide_with_gliclass` uses ordinary per-question results for a set
without attaching the last question's one-shot metadata to the whole set.

For levelled scores, a backend returns one score per level. OpenMed normalizes
them, reports `level_scores`, the `expected_level` index, a `scalar_score`
equal to the expected level divided by the highest index, and a confidence
equal to the most likely level's probability. The question abstains when that
confidence is below the calibration profile's minimum.

## System One and OpenAI-compatible Decisions bodies

`openmed.structured.decision_interop` converts requests and responses of the
decision-model wire shapes without network I/O:

| System One | OpenAI-compatible Decisions | OpenMed question |
| --- | --- | --- |
| `choice` | `choice` | `fixed_choice`, options in declared order |
| `noul` | `predicate` | `boolean_choice` over `("true", "false")` |
| `score` | `score` | `scalar_score` with ordered `levels` |

```python
from openmed.structured.decision_interop import (
    from_system_one_request,
    from_system_one_response,
    to_system_one_request,
    to_system_one_response,
)

request = from_system_one_request(system_one_body)
assert to_system_one_request(request) == system_one_body
outputs = from_system_one_response(request, server_response)
```

`from_system_one_request` and `from_openai_decisions_request` return a
`question_set` request; `to_system_one_request` and
`to_openai_decisions_request` render it back without loss for canonical
bodies. System One questions always carry `instructions` (`null` when unset);
OpenAI-compatible questions omit unset instructions and descriptions. Namespace,
purpose, calibration, and timeout are OpenMed policy fields that the wire
shapes do not carry, so callers pass them to the converters. OpenAI-compatible
inputs must be text; message and media inputs are rejected.

`from_system_one_response` and `from_openai_decisions_response` parse server
answers into one backend output per question, so OpenMed applies its own
calibration and abstention instead of trusting a server's choice or
confidence. Answers that do not match the declared questions, options, levels,
or probability bounds raise `DecisionConflictError`. Published servers shape
`score` answers differently, so the System One parser accepts a `legend` given
as `{"0": label}` or as a label list, `probabilities` keyed by level index or
level label or listed in level order, and an expected level reported as
`score` or `expected_level`; every variant must still match the declared
levels. `to_system_one_response`
and `to_openai_decisions_response` render OpenMed results. Non-success
questions carry their OpenMed `state` and `code`; choice and expected-level
selections are `null`, while available probabilities remain available for
review.

## De-identifying System One requests

`POST /v1/systemone` is a separate, opt-in privacy route for System One clients. Set `OPENMED_SERVICE_SYSTEM_ONE=1`, enable service authentication and positive service rate limits, and use `OPENMED_OFFLINE=1` with the English PII model already available locally. The caller needs both `decisions:write` and `pii:write`. The route is documented in OpenAPI even when disabled (404). Missing security configuration refuses service (503).

Send text or structured JSON in `state` and up to 32 named `questions`. The service renders structured state as text and masks it, instructions, option labels/descriptions and score-level labels with the local de-identifier. It checks for residual identifiers before calling the configured local decision backend. Question IDs and choice IDs become local ordinals during inference. The caller receives their own question and option labels back with the System One answers and a random `decision_id`.

```json
{"state":"A synthetic caller asks to change an appointment.","questions":{"callback":{"type":"noul","instructions":"Does this request need a scheduling callback?"}}}
```

Malformed bodies, images, video and audio are refused. A detector failure, abstention, malformed redaction, or residual safety-sweep finding refuses the entire request (422); no question is dispatched. The audit logger `openmed.service.systemone.audit` writes a keyed request digest, keyed question IDs, modes, answer states and entity counts. Its digest key is process-local and rotates on restart. No text or re-identification mapping is retained by this route. De-identification can miss identifiers: qualify the local detector for the language and input distribution before clinical use. System One outputs remain assistive and need human review.

## Local decision servers

Many decision models need a CUDA serving stack, a custom head, or a pinned
runtime, and ship their own server for `POST /v1/systemone` or the
OpenAI-compatible `POST /v1/decisions`. `DecisionServerBackend` is a
`specialist` backend that sends text requests to such a server through the
converters above and parses its probabilities, so OpenMed's calibration and
abstention still decide every question.

```python
from openmed.structured import decide
from openmed.structured.decision_server import DecisionServerBackend

backend = DecisionServerBackend(
    endpoint="http://127.0.0.1:8000/v1/systemone",
    model_id="vllm-sr/d3-mini",
    revision="<commit of the served weights>",
    license_id="Apache-2.0",
)
result = decide(request, backend=backend)  # a question set is sent once
```

Pass `protocol="openai_decisions"` for a `/v1/decisions` route, and
`served_model` when the server knows the model by another name; it is sent as
`model` and accepted when the server reports it. Reported model names are
compared without their organization prefix and letter case, and a different
model yields `conflict` (`decision_server_model_mismatch`). The model ID,
revision, and declared license are recorded in the backend identity, whose
`runtime` names the protocol and scope, for example
`system_one_server:loopback`. The license is model provenance; the operator checks terms. An optional `bearer_token` is sent as
`Authorization: Bearer` and never appears in representations, errors, or logs.

**Endpoint policy.** Endpoints are checked with the shared
[upstream endpoint policy](../security/mcp-upstream-policy.md):

- loopback is accepted by default: `127.0.0.0/8`, `::1`, or `localhost` when
  every resolved address is loopback, plus a Unix domain socket given as
  `unix_socket="/run/decider.sock"` (requests carry `Host: localhost`);
- a private-network host is reachable only when the operator lists its exact
  origin in `allowed_private_origins` **and** constructs the backend with
  `contains_phi=False`; every resolved address must be private (RFC 1918 or
  unique-local), and offline mode (`OPENMED_OFFLINE`) refuses it;
- `contains_phi` defaults to `True`, so requests marked as containing PHI never
  leave loopback; public hosts are always refused.

The endpoint is validated again on every call, and the client connects only to
the addresses approved for that call. Same-origin `307` and `308` redirects
are followed up to `max_redirects` (two by default); any other redirect, or a
redirect to another scheme, host, or port, is refused. Connection-level
retries (`max_retries`, one by default) reuse the same approved addresses, so
a request body is never resent to a different host. `timeout_ms` bounds the
whole exchange, including connection, redirects, and retries, and response
bodies are capped by `max_response_bytes` (1 MiB by default).

**States.** Server problems are typed states, never fabricated answers:

| Outcome | State | Code |
| --- | --- | --- |
| HTTP 400, 413, or 422 (for example over the server's input limit) | `unsupported` | `decision_server_input_rejected` |
| HTTP 404, 405, or 501 | `unsupported` | `decision_server_route_unsupported` |
| A question type without a wire shape | `unsupported` | `backend_unsupported` |
| Timeout, HTTP 408, or HTTP 504 | `failure` | `backend_timeout` |
| Refused or reset connection after retries | `failure` | `decision_server_unreachable` |
| HTTP 401 or 403 | `failure` | `decision_server_unauthorized` |
| HTTP 429 or 5xx | `failure` | `decision_server_unavailable` |
| Body that is not a JSON object, or answers that do not match the request | `failure` | `decision_server_response_invalid` |
| Body larger than `max_response_bytes` | `failure` | `decision_server_response_too_large` |
| Refused redirect | `failure` | `decision_server_redirect_refused` |
| Endpoint refused when the call is made | `failure` | `decision_server_endpoint_refused` |
| Reported model differs from the declaration | `conflict` | `decision_server_model_mismatch` |

Backend exceptions may carry a controlled `decision_code`, which `decide`
reports as the result code; the exception class still selects the state.
Errors and log records contain codes, counts, and timings only; error bodies
from the server are never read into results. Inputs are text or JSON text;
image and video inputs are not sent.

**Recipe: one model behind its own server.** The integration test
`tests/integration/test_decision_server_recipe.py` sends a synthetic
three-question request to a running server. It is marked `integration` and
`slow` and skips unless `OPENMED_DECISION_SERVER_ENDPOINT` is set, so it never
runs in CI. For example, with `vllm-sr/d3-mini` and the stdlib server packaged
with the model (follow its model card for hardware and dependencies; the
server binds `127.0.0.1` by default):

```bash
# In a separate environment for the model's own runtime:
hf download vllm-sr/d3-mini --local-dir d3-mini
pip install -r d3-mini/requirements.txt
python d3-mini/d3_server.py --model ./d3-mini --device cuda:0 --port 8000

# In the OpenMed development environment:
OPENMED_DECISION_SERVER_ENDPOINT=http://127.0.0.1:8000/v1/systemone \
OPENMED_DECISION_SERVER_MODEL=vllm-sr/d3-mini \
OPENMED_DECISION_SERVER_REVISION=<commit of the downloaded weights> \
pytest tests/integration/test_decision_server_recipe.py -m integration -q
```

Other servers documented by their model cards work the same way, for example
the h2o-lightning-4b shim on port 8741 (set
`OPENMED_DECISION_SERVER_PROTOCOL=openai_decisions` for `/v1/decisions`) or a
Mica server on port 8010. Optional variables set the license
(`OPENMED_DECISION_SERVER_LICENSE`, `NOASSERTION` if unspecified), the served model
name, and a bearer key. Check the terms for your served revision and declare them accurately.

## MCP

`openmed_decide` exposes the same request fields and canonical result schema.
It is declared read-only, non-destructive, idempotent, and closed-world. The
tool registry is generated from the same schema used by Python and REST, and
cross-surface drift tests compare complete synthetic results.

## Qualify a backend offline

Set abstention thresholds per decision on your own labelled cases before a
backend is used in a workflow. `openmed decision-qualify` fits thresholds on a
development file, freezes them, and reports how they hold on a separate
evaluation file. It makes no network calls and loads nothing that is not
already installed.

```bash
openmed decision-qualify \
  --backend-factory my_site.decisions:build_backend \
  --development /private/decisions/development.jsonl \
  --evaluation /private/decisions/evaluation.jsonl \
  --calibration-id site.triage \
  --profile-output /private/decisions/profiles.json \
  --json
```

Select exactly one backend. `--backend deterministic` uses the
dependency-free lexical backend. `--backend-factory module:function` imports a
trusted, already installed function that takes no arguments and returns a
`DecisionBackend`, such as an `EncoderDecisionBackend` around a local model.
The factory is called once per run. The command never registers the backend
or its profiles as a default, and the bundled calibration profile is
unchanged.

Each line of both files is one labelled case (this one is synthetic):

```json
{"id": "case-001", "mode": "fixed_choice", "input_text": "Synthetic review priority is clearly urgent.", "options": ["urgent", "routine"], "expected_choices": ["urgent"]}
```

`mode` is `fixed_choice`, `boolean_choice`, `ordered_preference` or
`multi_label`. Single-choice modes take exactly one expected choice; for
`ordered_preference` it is the option expected first. `scalar_score` is not
supported because the 1.0.0 calibration evaluator scores option choices. `id`
is optional and opaque. Malformed lines, unknown fields, duplicate IDs and
requests outside the limits below fail with a controlled error code and no
input values.

Thresholds are chosen per mode from the development file only:

- each development case is scored once, and the candidates are the observed
  development confidences, margins and option scores;
- the command keeps the candidate that covers the most development cases while
  selective accuracy stays at or above `--accuracy-floor` (default 0.9); ties
  prefer higher accuracy, then stricter thresholds;
- `fixed_choice`, `boolean_choice` and `ordered_preference` fit
  `minimum_confidence` and `minimum_margin`; `multi_label` fits
  `multi_label_threshold`. Fields that do not apply to a mode are set to 1.0,
  so a profile reused for another mode abstains;
- evaluation cases are scored only after the thresholds are fixed and never
  change them.

For each mode the report gives development and evaluation accuracy on covered
cases, coverage, abstention rate, expected calibration error (from
`evaluate_decision_calibration`) and result-state counts. Per option it gives
development and evaluation support and evaluation recall, keyed by the
`sha256:` digest of the option after NFKC normalization, case folding and
whitespace collapsing. Inputs appear only as the SHA-256 digest of each file's
bytes and a record count. The report holds no input text, option values,
record IDs or file paths.

`qualified` is true only when both files contain the same modes, no case
(same mode, normalized text and options) or ID appears in both files, every
declared option has at least `--min-examples-per-option` evaluation examples
(default 20), the backend returned no errors, and evaluation accuracy and
coverage meet `--accuracy-floor` and `--coverage-floor` (default 0.5). Data
problems give `status: insufficient`; unmet floors or backend errors give
`not_qualified`. The exit status is 0 only for `qualified`.

Profiles appear in the report's `profiles` field, and in `--profile-output`
(a new file with mode 0600 that is never overwritten), only when the run
qualifies. One profile is emitted per mode and named
`<calibration-id>.<mode>`. Its `in_domain_digest` pins the development file
and its `out_of_domain_digest` pins the evaluation file. Calibration IDs in
the `openmed` namespace are reserved for bundled profiles. Pass the profiles
to `decide` explicitly:

```python
import json

from openmed.structured import DecisionCalibrationProfile, DecisionRequest, decide

with open("/private/decisions/profiles.json", encoding="utf-8") as handle:
    profiles = {
        key: DecisionCalibrationProfile(**value)
        for key, value in json.load(handle).items()
    }

result = decide(
    DecisionRequest(
        mode="fixed_choice",
        input_text="Synthetic review priority is clearly urgent.",
        options=("urgent", "routine"),
        calibration_id="site.triage.fixed_choice",
    ),
    backend=backend,
    calibration_profiles=profiles,
)
```

The same run is available from Python as `qualify_decision_backend` in
`openmed.eval.decision_qualification`, which returns the report and its
`profiles()`. A qualified report means only that the backend met the selected
floors on the supplied files. It is not clinical validation, the defaults are
tooling defaults rather than clinical requirements, and every decision still
requires human review.

## Documentation-completeness question sets

`openmed.structured.decision_question_sets` ships versioned question sets as
data files, so a set can be reviewed once, qualified once and compared across
backends. The first set, `clinical_documentation_v1`
(`openmed.clinical_documentation` version `1.0.0`), asks whether a clinical
note documents seven items. Every question is `fixed_choice`, and every option
describes documentation state only:

| Question | Options |
| --- | --- |
| `allergy_list` | allergy list documented; no known allergies documented; allergy list not documented |
| `medication_list` | medication list documented; no current medications documented; medication list not documented |
| `smoking_status` | smoking status stated; smoking status not stated |
| `alcohol_use` | alcohol use stated; alcohol use not stated |
| `reason_for_visit` | reason for visit stated; reason for visit not stated |
| `vital_signs` | vital signs recorded; vital signs not recorded |
| `follow_up_plan` | follow-up plan stated; follow-up plan not stated |

The options name the question themselves and the set has no instructions, so
every backend can score it: request-aware backends, and encoder or
cross-encoder scorers that see only the text and the options.

Each set file carries:

- an intended-use record: documentation completeness review, tier
  `assistive_review`, clinician review, and excluded uses `diagnosis`,
  `treatment_selection` and `autonomous_action`;
- a `content_digest` over every other field, so changing any wording, option,
  order, title, version or intended-use field changes the digest;
- a `clinician_review` record of the exact digest a clinician reviewed.

A set loads only when a clinician review covers its digest. The bundled file
does not record a review yet, so `load_question_set()` refuses with
`clinician_review_missing`. A deploying site records its own review, keyed by
an opaque reference that names no person, and passes it in:

```python
from openmed.structured.decision_question_sets import (
    ClinicianReviewRecord,
    load_question_set,
    read_question_set_digest,
)

digest = read_question_set_digest("clinical_documentation_v1")  # what to review
question_set = load_question_set(
    "clinical_documentation_v1",
    clinician_review=ClinicianReviewRecord(
        reviewed_digest=digest,
        review_ref="site-review-0001",
        reviewed_on="2026-12-31",
    ),
)
```

A review of another digest is refused with `clinician_review_mismatch`. The
loader also lints every question identifier, option, description and
instruction against the versioned term list `wording_terms_v1.json`:
diagnostic terms (such as "condition", "diagnosis" or "does the patient
have"), directive terms (such as "start", "order" or "recommend") and digits.
Any match refuses the set with `wording_lint_failed`.
`lint_question_wording(questions)` returns value-free findings (question ID,
field, position, category and the matched list entry) for drafting your own
sets.

No calibration profile ships with a set. Qualify a backend for the set first.
Pass `question_set=` to `qualify_decision_backend`, with JSONL lines that map
every question to its expected option:

```json
{"id": "case-001", "input_text": "Synthetic note text.", "expected": {"allergy_list": "allergy list documented", "medication_list": "medication list not documented", "smoking_status": "smoking status stated", "alcohol_use": "alcohol use not stated", "reason_for_visit": "reason for visit stated", "vital_signs": "vital signs recorded", "follow_up_plan": "follow-up plan not stated"}}
```

```python
from openmed.eval.decision_qualification import qualify_decision_backend

report = qualify_decision_backend(
    backend,
    development="/private/decisions/documentation-dev.jsonl",
    evaluation="/private/decisions/documentation-eval.jsonl",
    calibration_id="site.documentation",
    question_set=question_set,
)
```

One threshold pair is fit for the whole set on the development file, then
frozen. The report's `questions` field lists, per question:

- the definition digest;
- development and evaluation coverage, accuracy, abstention rate and state
  counts;
- per-option support and recall, keyed by option digest.

The backend qualifies only when every question meets the accuracy, coverage
and option-support floors on its own. One question below a floor fails the
run, with a reason such as
`evaluation_accuracy_floor_unmet_question_smoking_status`. The emitted profile,
`site.documentation.question_set`, records the set's content digest as its
`in_domain_digest` and the method `question_set_development_max_coverage`.
The report holds no note text, option wording, record IDs or paths.

`run_question_set` refuses any other profile before the backend sees the
note. The synthetic default profile is refused with
`default_calibration_refused`. A profile qualified on another digest, or by
another method, is refused with `calibration_not_qualified_for_set`:

```python
from openmed.structured.decision_question_sets import (
    documentation_checks,
    run_question_set,
)

(profile,) = report.profiles().values()
result = run_question_set(
    question_set, note_text, backend=backend, calibration_profile=profile
)
checks = documentation_checks(
    result,
    source_span={"start": 0, "end": len(note_text)},
    question_set=question_set,
)
for suggestion in checks.suggestions:
    print(suggestion.suggestion["question_id"], suggestion.suggestion["documentation_state"])
for item in checks.needs_review:
    print(item["question_id"], item["state"], item["code"])
```

`documentation_checks` wraps each answered question in a `GuardedSuggestion`
through `build_guarded_suggestion`. Each suggestion carries:

- the mandatory decision-support disclaimer;
- `requires_clinician_review` true and `autonomous_decision` false;
- the question's confidence;
- the source span reduced to its offsets;
- provenance with the backend, calibration ID and set digest.

Abstained, failed and unanswered questions produce no suggestion and are
listed in `needs_review` with their state and code. Nothing here edits a
note, files a documentation query or triggers an order. A clinician reviews
every answer before anyone acts on it. The set is English only, and it checks
whether something is written down, never whether it is clinically right.

## Shadow a challenger backend

`ShadowDecisionRunner` in `openmed.structured.decision_shadow` scores a
candidate backend on the same requests as the backend in use, without
changing what callers receive. The champion is decided exactly as `decide`
would decide it, and its result (or its exception) is returned unchanged. The
challenger is decided on a separate thread that inherits the caller's
clinician-review scope:

```python
from openmed.structured.decision_shadow import ShadowDecisionRunner

runner = ShadowDecisionRunner(
    champion_backend,
    challenger_backend,
    calibration_profiles=profiles,
    timeout_ms=2000,
    sink=records.append,
)
comparison = runner.compare(request, request_ref="case-001")
result = comparison.result  # the champion's result, unchanged
record = comparison.record.to_dict()  # value-free paired outcome
```

`runner.decide(request)` returns only the result. `runner.shadow(request,
result)` scores only the challenger for a result the champion already
returned, for use off the response path.

The challenger starts first and runs while the champion is decided; the call
then waits for it at most `timeout_ms` (default: the request's `timeout_ms`),
measured from the start of the call. A challenger that raises, returns a
malformed output or runs out of time never changes the result:

| `outcome` | `failure_code` | When |
| --- | --- | --- |
| `compared` | none | The challenger returned a result that is not a backend failure. |
| `challenger_failed` | the challenger result's code, such as `backend_failure` | The challenger result is a `failure`. |
| `challenger_timeout` | `shadow_timeout` | The challenger did not return within its budget. |
| `challenger_error` | `shadow_error` | The challenger could not be decided or paired. |
| `challenger_busy` | `shadow_busy` | `max_in_flight` challengers (default 1) were still running. |

A challenger that overruns its budget keeps its slot until it returns, so a
hung challenger produces `challenger_busy` records rather than more threads.

Each record holds, per question and in request order, the question ID, mode,
definition digest and option and level counts, and for each side the state,
code, chosen and ranked option indices, calibrated option or level scores,
confidence, margin, scalar score and expected level. It adds the confidence
delta (challenger minus champion), agreement, both backend identities, the
outcome, a random `pair_id`, the optional caller `request_ref` and a keyed
`hmac-sha256:` request digest. Both sides agree when they reach the same
state and choose the same option indices; `scalar_score` questions agree when
both scalar scores are within `scalar_tolerance` (default 0.05). Agreement is
`null` without a challenger result. Records never contain the input, options,
levels, instructions or descriptions, and `runner.snapshot()` returns
cumulative counts only. The digest key is random per runner unless you pass
`digest_key`.

`comparison.challenger_result` keeps the challenger's full result in memory
for pairs you label after review; it is not part of the record. The runner
records evidence only: it never promotes a backend, and both results still
require human review.

## Export encoder backends to ONNX

`export_decision_onnx` in `openmed.onnx.decision_export` exports a local
encoder or cross-encoder decision model to ONNX for CPU and edge runtimes. It
keeps the graph only when it decides the same way as the source model. Install
the `onnx` extra. The GLiClass backend keeps its own runner for the upstream
graph.

You supply the PyTorch module and a `DecisionGraphAdapter`. The adapter turns
one request into the graph's integer tensors and turns the graph's `logits`
back into option scores:

```python
from openmed.onnx.decision_export import DecisionGraphAdapter, export_decision_onnx

adapter = DecisionGraphAdapter(
    kind="cross_encoder",
    encode=encode_pairs,  # (input_text, options, mode) -> {"input_ids": ..., "attention_mask": ...}
    postprocess=to_option_scores,  # (logits, options, mode) -> scores in [0, 1]
)
result = export_decision_onnx(
    model,
    adapter,
    "exports/triage-cross-encoder",
    backend_id="site.triage.cross_encoder",
    model_id="site/triage-cross-encoder",
    revision="0123456789abcdef0123456789abcdef01234567",
    license_id="Apache-2.0",
)
```

The graph has fixed input names (`input_ids`, `attention_mask` and,
optionally, `token_type_ids`), one `logits` output and dynamic batch and
sequence axes. The export traces into a private staging directory, opens the
graph on `CPUExecutionProvider` and checks its tensor names. It then decides
every parity fixture twice with `decide`, once through the PyTorch module and
once through the ONNX graph. Parity requires, for every question:

- the same state and code;
- the same choices, and for `ordered_preference` the same ranking except
  between options the source scored within the tolerance;
- option and level scores, confidence, margin, scalar score and expected level
  within `tolerance` (default `1e-4`).

The default fixtures (`synthetic_decision_parity_fixtures()`) cover every
option mode and levelled `scalar_score`. Pass `fixtures=` to use your own
synthetic requests. A source model that fails, is denied or is unsupported on
a fixture stops the export with `reference_not_scored`, so parity cannot pass
vacuously. Like `decide`, the check needs an acknowledged clinician-review
scope.

Only on parity does the export move `decision.onnx` (and any external-data
sidecar) into the output directory and write `openmed-decision-onnx.json`.
The manifest holds:

- the backend identity and kind;
- graph names, opset and execution provider;
- the SHA-256 digest and size of each file;
- the fixture count, modes and digest;
- the parity summary: examples, questions, state, choice and score matches,
  the largest score difference, the tolerance and any mismatched fixture
  indices.

It holds no fixture text or option values. When parity fails, the graph is
deleted, nothing is written, and `DecisionExportError` is raised with code
`decision_parity_failed` and the report attached. Other fixed codes are
`output_exists` (existing files are never overwritten), `export_failed`,
`session_failed`, `io_contract_mismatch`, `invalid_fixtures`,
`invalid_tolerance`, `invalid_opset` and `clinician_mode_required`. A
qualified export means only that the two runtimes agree on the fixtures. It is
not clinical validation.

## Limits and privacy

- input text is capped at 8,192 characters and 32,768 UTF-8 bytes unless
  `max_input_chars` raises the bound, up to 131,072 characters and four bytes
  per character;
- each request accepts at most 64 options, each bounded by characters and
  encoded bytes;
- question sets hold at most 32 questions; instructions are capped at 2,048
  characters, option descriptions at 1,024, and all question text at 64 KiB;
- timeouts range from 1 through 30,000 milliseconds;
- batches contain at most 32 requests and have an aggregate character cap;
- duplicate normalized options, control characters, invalid versions, and
  unknown fields fail closed;
- safe metadata contains lengths, counts, policy identifiers, and backend
  provenance, never input text or option values;
- for `1.1.0` and later requests, safe metadata and `decision_audit_record` add question
  IDs, modes, option and level counts, and a SHA-256 digest of each question
  definition, never the input, instructions, options, or option descriptions.

The default path makes no network calls. `DecisionServerBackend` is opt-in
and reaches only loopback, a Unix socket, or an operator-approved
private-network origin for requests not marked as containing PHI. Model
weights, calibration fixtures,
and restricted clinical datasets are not bundled. Calibration reports use
synthetic or operator-provided fixtures and emit aggregate metrics and digests
without retaining source text.

## Compatibility

The current request and result schema version is `1.2.0` with `same_major`
compatibility. `1.1.0` added the question fields above. `1.2.0` adds the
optional `media` field and widens backend license provenance to a bounded
license expression plus an optional `license_sha256`; that provenance
describes the backend, so the `1.2.0` documents allow it in results of any
`1.x` version.

A request that omits `schema_version` resolves to the lowest version carrying
every field it uses: `1.0.0` for the base fields, `1.1.0` for the question
fields and `1.2.0` for `media`. Requests of an earlier version therefore keep
deciding exactly as before, and their results keep that version's fields. A
request that declares `1.0.0` cannot use extension fields, and one that
declares `1.1.0` cannot carry `media`. `1.1.0` and later results always carry
`questions`, `level_scores`, and `expected_level`. Frozen `1.0.0` and `1.1.0`
requests, results and documents are kept as compatibility fixtures and must
keep validating and deciding exactly as recorded.

Same-major migration preserves unknown result fields under `extensions`;
different major versions are rejected. Migrating a `1.1.0` or later result to
`1.0.0` moves non-empty question fields into `extensions`, and migrating back
restores them; question-set results cannot be expressed in `1.0.0`. Results
have the same fields at `1.1.0` and `1.2.0`.

Every published version of each document is pinned by fingerprint. Changing a
committed decision schema without bumping `DECISION_SCHEMA_VERSION`, freezing
the previous documents and pinning the new fingerprints fails CI. The
committed JSON Schemas, OpenAPI artifact, MCP registry, and client surfaces
are checked for drift in CI.
