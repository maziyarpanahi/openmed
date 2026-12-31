# OpenMedKit (Swift Package)

## Local agent review and receipt evidence

OpenMedKit parses content-free agent metadata with strict, bounded JSON:

| Swift value | Existing Python wire contract |
| --- | --- |
| `AgentArtifactReference` | `ArtifactReference`, envelope version `1` |
| `AgentReviewerHandoff` | `openmed.agent.reviewer_handoff.v1` |
| `AgentApprovalReceipt` | `openmed.agent.approval_receipt.v2` |
| `AgentRunEvidence` | `openmed.agent.run_summary.v1` |
| `AgentOMOPPreview` | `openmed.interop.omop.mutation_batch.v1` |
| `AgentApprovalEvidenceResult` | `openmed.agent.approval_evidence.v1` |

The handoff and artifact parsers retain Python's optional default version
fields. Other envelopes require their exact version. Unknown fields, duplicate
keys (including escaped duplicates), non-finite numbers, numeric booleans,
fractional integer fields, unsupported versions and malformed identifiers fail
with fixed `AgentGovernanceError` codes. No rejected values enter diagnostics.
Receipt/report inputs are bounded to 64 KiB; other inputs to 1 MiB, with a
depth limit of 16 and a 200,000-node limit. Handoffs have at most 64 unique
evidence references and whole-second UTC timestamps with exclusive expiry.
Run summaries use the existing Python count, duration and sorted/unique bounds.

`canonicalJSON()` emits Python-compatible sorted compact ASCII JSON. The OMOP
parser checks both the preview digest and the batch's ordered row-digest
commitment. It exposes typed mutation/issue metadata, never staged row values.
It cannot establish the provenance of a supplied snapshot or row digest. This
version supports the native OMOP preview and opaque preview artifact references;
it does not interpret other domain-specific preview envelopes or execute a
mobile workflow.

A v2 receipt contains only its schema version, action/token digests and an `approved`
code. Reviewer role and validity bounds stay in protected local custody. Legacy
role or timestamp fields are rejected. A parsed receipt or report is not approval authority. Configure a local custody
lookup only after the application has authenticated a reviewer and consumed the
original approval in its own trusted store:

```swift
// receiptJSON is previously consumed evidence from application-owned custody.
// localCustody is a protected local lookup established after approval consumption.
// Its AgentReceiptCustody observations bind the exact digest, role and private validity.
let receipt = try AgentApprovalReceipt.parse(receiptJSON)
let verifier = AgentLocalApprovalEvidenceVerifier(authority: { digest in
    guard let custody = localCustody[digest] else { return .unrecognized }
    return .recognized(custody)
})
let observation = try verifier.verify(
    receipt, actionDigest: currentlyReviewedActionDigest,
    reviewerRole: expectedReviewerRole)
// observation.reasonCode records a local evidence check for the review UI.
// observation.authorizesClinicalAction always remains false.
```

Omitting the lookup returns `unsupported_authority`. An unrecognized digest,
failed lookup, expired/future receipt, changed action/role, replay, failed clock
or unavailable replay store remains a typed refusal. Time is checked again
after custody lookup against its private consumption time and exclusive expiry.
The Python lookup returns an actual verifier-created `ApprovalAuthorization`;
a bare recognized flag cannot supply custody. Swift hosts provide a local
`AgentReceiptCustody` observation from their protected approval store. It has no
JSON decoder or serializer and cannot authorize dispatch. Recognized presentations are atomically claimed before
action/role comparison, so a changed-action presentation is burned and cannot
be retried under the original action. The default replay store is thread-safe
and process-local; applications sharing evidence across processes or launches
must inject an atomic application-owned store. It supplements the original
durable approval nonce custody and never replaces dispatch authorization.

The Python counterpart is `openmed.agent.approval_evidence`; the strict native
OMOP projection parser is `openmed.agent.review_previews`. These APIs contain
no signing, receipt issuance, dispatch callback, EHR connection or cloud
fallback. Serialized `verified` observations cannot authorize another caller.
Descriptions contain only controlled codes/counts; explicit canonical JSON
contains opaque references and digests and should remain in local custody.

Both platforms consume versioned synthetic vectors at
`tests/fixtures/agent/governance_parity/v1.json`. Python regenerates the receipts
from test-only signed approval consumption and the other packets from their
native producers. Native Swift tests compare canonical bytes/digests, strict
refusals, changed-action/role burns, replay and expiry. These are offline wire
and local-boundary checks, not clinical validation or a mobile execution claim.

## Guarded clinical briefs

Maple has a structured `.brief` task. Use `OpenMedMaple.brief(source:
originalIdentifiers:evaluate:privacyCheck:)` to buffer generation and validate a
complete local evaluation packet before exposing it. The `evaluate` callback
must execute reviewed-evidence and calibrated NLI verification **on-device**;
it must not manufacture review history or call a cloud service. No verifier or
calibrated checkpoint is implicitly installed by this API.

The native boundary independently enforces source/output digest binding,
identifier leakage, the human-review/non-diagnostic safety envelope, exact
Unicode-scalar citation boundaries and entailment verdicts. `ClinicalBrief`
exposes summary, citations, verdicts and digest. `responseJSON()` is protected
output; `auditJSON()` excludes generated text. Typed failures never contain
prompts, model responses or private exception strings. Missing local model files
fail closed through the existing Maple runtime, with no cloud fallback.

The scan demo now renders verified citations after de-identification. Configure
its `briefEvaluator` and `briefPrivacyCheck` with trusted local integrations;
without them the action displays a review-configuration refusal instead of the
previous unverified reasoning answer. This is an integration boundary, not a
bundled native NLI implementation or clinical readiness claim.

Python and Swift consume `tests/fixtures/clinical/brief_parity/verified.json`.
The Python test regenerates the packet from the composed pipeline with explicit
test-only NLI/privacy doubles. The Swift test checks the native guards and
byte-identical protected response for that fixed output. This proves wire and
guard interoperability, not independent Swift reimplementation of all Python
metrics or model-quality equivalence.

The fixture also tests source-identifier matching, including two-character Han
names, unspaced scripts, recognized Hangul particles and full-width, confusable,
canonical and zero-width variants. Native matching preserves whitespace parts,
its existing punctuation-separated components of at least three characters,
and word boundaries for spaced scripts. The shared fixture records native-only
component matches explicitly; Python retains its whitespace-part contract.
Its confusable mappings mirror the
existing Python detector inventory; the shared controls cover every mapping.
See [summarization](clinical/summarization.md) for the remaining risks from
inflected names and unrecognized suffixes. This guard complements `privacyCheck`.

OpenMedKit is the Swift package for running OpenMed models in **macOS**,
**iOS**, **iPadOS**, **watchOS**, and **visionOS** apps.

OpenMedKit currently supports two Apple backends:

- **MLX** for Apple Silicon Macs and real iPhone/iPad devices
- **CoreML** for bundled Apple model packages, including constrained watchOS
  and visionOS Nano artifacts

Swift MLX supports the first OpenMed artifact families used by the public Apple demos:

- `bert`
- `distilbert`
- `roberta`
- `xlm-roberta`
- `electra`
- `deberta-v2` / DeBERTa-v3-backed experimental GLiNER-family artifacts
- `openai-privacy-filter`
- `privacy-filter-nemotron` / `privacy-filter-multilingual` artifacts through the OpenAI Privacy Filter runtime
- `cohere-compass` for native-resolution text-and-image generation with North
  Micro Vision
- DeepGrove `maple` causal language models through the dedicated local
  `OpenMedMaple` runtime

ModernBERT, Longformer, EuroBERT, Qwen3, and additional architecture families are still part of the broader rollout work.

## Requirements

- iOS 17+ / macOS 14+ / watchOS 10+ / visionOS 1+
- Xcode 26.4+ (Swift 6.3 toolchain). The pinned `mlx-swift` 0.32.3 manifest
  needs it, and SwiftPM resolves the whole dependency graph, so CoreML-only
  apps need it too.
- For MLX:
  - Apple Silicon Mac, or
  - a real iPhone/iPad device
- For CoreML:
  - a compatible `.mlpackage` or `.mlmodelc` bundle plus `id2label.json`

iOS Simulator is **not** a Swift MLX validation target.
watchOS and visionOS use the CoreML-only `PlatformModel` surface and require an
INT8 Nano-tier artifact. See [Apple Platform Support](./runtimes/apple-platforms.md)
for selection limits and simulator validation.

The Swift packages OpenMedKit links, their licenses, and the files each backend
loads offline are listed in
[Export Toolchains, Artifact Licenses and Redistribution](security/export-redistribution.md).

Maple Preview 2-bit is a multi-gigabyte generative model. Test it on recent
Apple hardware with sufficient storage and memory; keep a smaller specialized
model available when the product must support constrained devices.

## Apple Platform Matrix

| Use case | Recommended path |
|---|---|
| Python on Apple Silicon Mac | `openmed[mlx]` |
| Swift app on Apple Silicon macOS | `OpenMedKit` + MLX or CoreML |
| Swift app on real iPhone/iPad | `OpenMedKit` + MLX or CoreML |
| Swift app on iOS Simulator | CoreML only |
| Swift app on Apple Watch | `PlatformModel` + Nano INT8 CoreML |
| Swift app on Apple Vision Pro | `PlatformModel` + Nano INT8 CoreML |
| Older Apple OS support | CoreML |

## Install OpenMedKit

### Xcode

1. Open your app project in Xcode.
2. Choose `File > Add Package Dependencies...`
3. Enter `https://github.com/maziyarpanahi/openmed`
4. Add the `OpenMedKit` product to your app target

### Swift Package Manager

```swift
dependencies: [
    .package(url: "https://github.com/maziyarpanahi/openmed.git", from: "4.3.0"),
]
```

Then add the product:

```swift
.target(
    name: "YourApp",
    dependencies: [
        .product(name: "OpenMedKit", package: "openmed"),
    ]
)
```

### Privacy Manifests

The `OpenMedKit`, `OpenMedExtensionSupport`, `OpenMedShareExtension` and
`OpenMedActionExtension` products each ship a `PrivacyInfo.xcprivacy` at the
root of their resource bundle. The manifests declare no tracking, no tracking
domains and no collected data types. `OpenMedKit` declares four required-reason
API categories: system boot time (`35F9.1`) for monotonic session and latency
timers, disk space (`E174.1`) for the bundle cache's free-storage check before
it stages or evicts generations, file timestamps (`C617.1`) for the
modification dates `OpenMedModelStore.listCachedModels` reports for model
snapshots inside the app's cache directory, and user defaults (`AC6B.1`) for
reading the managed app configuration that an MDM server installs. The extension targets
use none, so their accessed API lists are empty. The test-support
`OpenMedPrivacySweep` target, which no product exposes, declares system boot
time (`35F9.1`) for its sweep time budget. The scan demo declares user defaults
access with reason `CA92.1` for its saved engine choice and clinical presets.

CI runs an offline scan that maps Apple's required-reason API symbols in the
kit and scan demo Swift sources to their categories: file timestamps, system
boot time, disk space, active keyboards and user defaults, including SwiftUI
`@AppStorage`. Comments and string-literal text are ignored, but code inside
string interpolation is scanned. The scan fails when a category is used without
an approved reason in the covering manifest, when a kit target has no manifest,
or when a manifest declares tracking or collected data:

```bash
python scripts/release/check_privacy_manifests.py
```

### Which manifest SwiftPM resolves

Adding the repository URL resolves the root `Package.swift`. That is the
consumer-facing manifest. `swift/OpenMedKit/Package.swift` is a mirror that the
demos and the iOS, watchOS and visionOS CI lanes build. The two must declare
the same dependencies, version requirements, products, platforms and target
conditions; only target source paths differ. The Swift workflow runs
`scripts/release/check_swift_manifest_drift.py` to compare normalized
`swift package dump-package` output for both. It also runs
`scripts/check_swift_root_consumer.sh` to build a consumer that requires the
root package by version and references `OpenMedMaple` and the Compass runtime
on macOS and for iOS.

Every dependency is a tagged release. `mlx-swift-lm` 3.32.3 is the first tag
that carries the multimodal RoPE state fix that Compass needs. SwiftPM refuses
revision-pinned dependencies inside a package that apps require by version.

Some symbols compile only on some platforms:

| Symbols | Compiled when | Platforms |
|---|---|---|
| `OpenMed`, `OpenMedZeroShotNER`, `OpenMedZeroShotClassifier`, `OpenMedRelationExtractor` | `MLX` and `Tokenizers` are importable | iOS, macOS |
| MLX token-classification, GLiNER and privacy-filter runtimes | `MLX` is importable | iOS, macOS |
| `OpenMedMaple`, including `brief(source:originalIdentifiers:...)` | `MLX`, `MLXNN`, `MLXLMCommon`, `MLXLLM` and `Tokenizers` are importable | iOS, macOS |
| `OpenMedVisionLanguageModel` and `OpenMedVisionLanguageGeneration` (Compass) | `MLXLMCommon` and `Tokenizers` are importable | iOS, macOS |
| `PlatformModel` and the CoreML path | always | iOS, macOS, watchOS, visionOS |

The MLX, `mlx-swift-lm`, `swift-transformers` and ZIPFoundation products are
linked only for iOS and macOS. iOS Simulator builds compile the MLX symbols, but
MLX cannot run there.

## Quick Start: Swift MLX

This is the new on-device path for supported OpenMed MLX artifacts.

```swift
import OpenMedKit

let modelDirectory = try await OpenMedModelStore.downloadMLXModel(
    repoID: "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-mlx"
)

let openmed = try OpenMed(
    backend: .mlx(modelDirectoryURL: modelDirectory)
)

let entities = try openmed.extractPII(
    "Patient John Doe, DOB 1990-05-15, SSN 123-45-6789"
)
```

That MLX model directory must contain:

- `openmed-mlx.json`
- `config.json`
- `id2label.json`
- tokenizer assets
- `weights.safetensors` preferred, `weights.npz` fallback

The same converted MLX artifact is now intended to work in both:

- Python on Apple Silicon
- Swift via OpenMedKit

OpenMedKit prefers the new self-contained artifact layout above. Older MLX repos that were uploaded before `openmed-mlx.json` and tokenizer asset bundling still load from `config.json`, but their tokenizer is no longer fetched implicitly: add the tokenizer files to the directory, or opt into a pinned download as described in [Offline Tokenizer Assets](#offline-tokenizer-assets).

## Quick Start: North Micro Vision

`OpenMedVisionLanguageModel` is the native OpenMedKit Cohere Compass runtime.
It loads the same 4-bit, 5-bit, 6-bit, 8-bit, and bf16 repositories as the
Python OpenMed runtime and performs prompt formatting, native-resolution image
processing, vision encoding, and autoregressive generation on the device:

```swift
import OpenMedKit

let model = try await OpenMedVisionLanguageModel.load(
    modelID: "OpenMed/North-Micro-Vision-Instruct-6bit-mlx"
)

let result = try await model.generate(
    "List the visible medication and dose.",
    imageURL: clinicalDocumentURL,
    maxTokens: 128
)

print(result.text)
```

Text-only generation uses the same loaded model:

```swift
let explanation = try await model.generate(
    "Explain why local processing can improve clinical-document privacy.",
    maxTokens: 96
)
```

For an app-managed or air-gapped artifact, bypass Hub download entirely:

```swift
let model = try await OpenMedVisionLanguageModel.load(
    modelDirectory: bundledOrCachedModelDirectory
)
```

The directory must include `config.json`, `preprocessor_config.json`, tokenizer
and chat-template assets, and the model safetensors payload. OpenMedKit does not
send prompts, images, or generated text to a service and does not provide a
cloud fallback. The initial Hub download is a separate network boundary; cache
or bundle the artifact before processing PHI.

North Micro Vision is useful for document OCR, chart questions, visual
grounding, and structured extraction, but its output is generative. Validate
every consequential field against the source document, apply OpenMedKit privacy
policies before an authorized export, and never auto-trigger diagnosis or
treatment from the result.

## Maple Preview: Local Generative Tasks

`OpenMedMaple` loads the exact-head
[`deepgrove/maple-preview-2bit-mlx`](https://huggingface.co/deepgrove/maple-preview-2bit-mlx)
checkpoint from a complete local directory. It supports de-identification,
entity extraction, relation extraction, evidence-grounded reasoning, and chat.
It never downloads, logs, or persists document text; the host app controls model
acquisition and must pass a local directory.

```swift
import OpenMedKit

let modelDirectory = URL(fileURLWithPath: "/path/to/maple-preview-2bit-mlx")
guard OpenMedMaple.isModelDirectoryReady(modelDirectory) else {
    fatalError("Download Maple's required config, tokenizer, and three weight shards first")
}

let maple = try await OpenMedMaple(modelDirectoryURL: modelDirectory)
let masked = try await maple.complete(
    OpenMedMapleRequest(task: .deidentify, document: scannedText)
)

let clinical = try await maple.complete(
    OpenMedMapleRequest(
        task: .relationExtraction,
        document: masked.redactedText ?? "",
        entityLabels: ["condition", "medication", "dosage", "follow-up plan"],
        relationLabels: ["treated with", "has dosage", "requires follow-up"]
    )
)

let brief = try await maple.complete(
    OpenMedMapleRequest(
        task: .reasoning,
        document: masked.redactedText ?? "",
        question: "What facts, uncertainties, and follow-up items are documented?"
    )
)

var streamedAnswer = ""
let chat = try await maple.complete(
    OpenMedMapleRequest(
        task: .chat,
        document: masked.redactedText ?? "",
        question: "What follow-up is documented?"
    ),
    onFinalAnswerChunk: { chunk in
        await MainActor.run {
            streamedAnswer.append(chunk)
        }
    }
)
```

For multi-turn chat, pass the prior non-system turns through `messages` and the
new prompt through `question`. Keep the `document` de-identified: OpenMedKit's
prompt builder treats it as untrusted input, requests final answers without
chain-of-thought, and adds a clinician-review boundary, but application-level
data minimization remains required.

`onFinalAnswerChunk` is called only for reasoning and chat, and only after Maple
closes its private reasoning segment. De-identification, entity extraction, and
relation extraction remain buffered until OpenMedKit has parsed complete JSON,
validated its label vocabulary, repaired exact source spans, and dropped
relations with unverified endpoints. The returned `chat.answer` is the canonical
final value and can replace the accumulated UI text when generation completes.

For de-identification, the generated rewrite is never trusted directly:
OpenMedKit deterministically masks the validated source spans so unrelated
clinical text cannot be silently rewritten. The runtime pins the public checkpoint revision in
`OpenMedMaple.pinnedRevision`. Required files are exposed through
`OpenMedMaple.requiredModelFiles`; the optional approximate
`model-flashhead.safetensors` is not used. Structured outputs are parsed only
after spans are validated or repaired against the source document, and
relations with unverified endpoints are dropped.

## Generative Runtime Protocol

`OpenMedGenerativeRuntime` is the one contract every on-device text generator
in OpenMedKit follows, so an app can hold any runtime without switching on
concrete model types. Its vocabulary matches the Python generative contract:
`OpenMedGenerationFinishReason` raw values are `stop`, `length`, `cancelled`,
`deadline_exceeded`, `budget_exceeded` and `abstained`, and
`OpenMedGenerationReleasePolicy` raw values are `hold_until_validated` and
`visible_after_reasoning`.

```swift
import OpenMedKit

func draft(with runtime: some OpenMedGenerativeRuntime, note: String) async throws {
    let request = OpenMedGenerationRequest(
        messages: [OpenMedGenerationMessage(role: .user, content: note)],
        maxOutputTokens: 256,
        releasePolicy: .visibleAfterReasoning
    )
    for try await event in runtime.stream(request) {
        switch event {
        case .delta(let text):
            show(text)  // protected text; never log it
        case .final(let result):
            // result.reviewRequired is always true.
            finish(result.text, reason: result.finishReason)
        }
    }
}
```

- `stream(_:)` returns an `AsyncThrowingStream<OpenMedGenerationEvent, Error>`:
  zero or more `delta` events and exactly one `final` event, after which the
  stream emits nothing.
- Under `holdUntilValidated`, the default and the right choice for structured
  tasks, no `delta` is emitted; the only text is in the final result, after
  the runtime validated it.
- Cancelling the consuming task, or dropping the stream, cancels the run. A
  consumer still listening receives a `final` event with finish reason
  `cancelled` and no text. `generate(_:)` maps task cancellation to the same
  `cancelled` result instead of throwing.
- An abstained result carries a `MultimodalAbstentionReason` code from the
  shared abstention vocabulary, no text and zero output tokens. `cancelled`,
  `deadline_exceeded` and `budget_exceeded` results carry no text.
- Requests, messages, events and results print counts, limits, codes and a
  SHA-256 output digest only. Prompt, stop sequences and generated text never
  appear in `description`, `debugDescription` or reflection.
- `OpenMedGenerativeRuntimeMetadata.localOnly` is always `true` and
  `requiresNetwork` always `false`. `release()` frees model resources.

`OpenMedFakeGenerativeRuntime` replays scripted chunks without loading a model,
for app tests and previews.

### Maple as a generative runtime

`OpenMedMaple` conforms to `OpenMedGenerativeRuntime`, so it can be used
wherever a generative runtime is expected:

```swift
let runtime: any OpenMedGenerativeRuntime = maple
for try await event in maple.stream(
    OpenMedMapleRequest(task: .chat, document: deidentifiedText, question: "What follow-up is documented?")
) {
    switch event {
    case .delta(let text): streamedAnswer.append(text)
    case .final(let result): show(result.text, notice: result.notice)
    }
}
await runtime.release()  // unloads the model
```

- `stream(_: OpenMedMapleRequest, maxOutputBytes:)` runs one Maple task.
  De-identification, entity extraction, relation extraction and brief tasks use
  `holdUntilValidated`: nothing streams, and the final text is the validated
  response (canonical JSON with sorted keys, spans repaired against the
  source; brief releases its validated answer). Reasoning and chat use
  `visibleAfterReasoning`: final-answer text streams after Maple closes its
  private reasoning segment, and the final text is the parsed answer.
- `stream(_: OpenMedGenerationRequest)` treats a free-form request as a chat
  turn: Maple's fixed `OpenMedMaplePrompt.systemPolicy` comes first, followed by
  the request as one user prompt (caller system messages stay inside it). The
  request's release policy applies.
- Generation stays greedy and is capped at 4,096 output tokens. A generation
  that hits the token limit or the byte ceiling finishes with `length`;
  cancellation finishes with `cancelled`; output that fails parsing or
  validation abstains with `schema_violation`; an unloaded runtime abstains with
  `provider_unavailable`. Structured output larger than the byte ceiling
  abstains with `resource_limit` instead of releasing truncated JSON.
- Every result requires review and carries the `generate_text` assistive-review
  notice. `metadata.estimatedMemoryBytes` is the size of the pinned weights.
- `complete(_:onFinalAnswerChunk:)` is unchanged and remains available.

### Admitting runs under thermal and memory pressure

Large decoders can push a phone into a serious thermal state or out-of-memory
termination. `OpenMedAdmittedGenerativeRuntime` wraps any generative runtime
and decides, before each run, whether to call it:

```swift
let gated = OpenMedAdmittedGenerativeRuntime(
    wrapping: runtime,  // any OpenMedGenerativeRuntime
    budget: try OpenMedGenerativeAdmissionBudget(fairMaxOutputTokens: 256)
)
let result = try await gated.generate(request)
auditLog.append(result.admission?.description ?? "")  // codes and counts only
```

| Reading | Decision |
| --- | --- |
| `nominal` | Admitted with the request's output ceiling |
| `fair` | Admitted; the output ceiling drops to `fairMaxOutputTokens` when configured |
| `serious`, `critical` or unknown | Refused: abstains with `resource_limit`; the runtime is not called |
| Memory need plus headroom above available memory | Refused: abstains with `resource_limit` |

- Thermal readings come from `AppleSystemThermalSource` (`ProcessInfo`
  thermal state) or any `MultimodalThermalSource`, the same source the
  multimodal thermal gate uses.
- The memory need is the runtime's `metadata.estimatedMemoryBytes` by default,
  a fixed `.bytes(_:)` value, or `.notChecked` for a runtime whose model is
  already resident (Maple's estimate is its weight size, so pass `.notChecked`
  once it is loaded). Available memory comes from `os_proc_available_memory()`
  on iOS, watchOS and visionOS; macOS has no per-process limit, so the memory
  check passes there. An unknown value never refuses a run.
- `result.admission` (`OpenMedGenerativeAdmissionRecord`, `Codable`) records the
  decision, the shared admission reason (`ready`, `resources`,
  `observation_unavailable`), the thermal state and token and byte counts. It
  never holds prompt or output text.
- Admission never shortens input, retries, or switches models.

## Apple Foundation Models

### Availability

`OpenMedFoundationModelsAvailability.current(language:)` tells an app, before a
user starts, whether the on-device Apple Foundation Models system model can
serve a request. It never starts a session, downloads anything or uses the
network.

```swift
switch OpenMedFoundationModelsAvailability.current(language: "en") {
case .available:
    offerFoundationModels()
case .deviceNotEligible, .appleIntelligenceNotEnabled, .modelNotReady, .frameworkUnavailable:
    prepareProvisionedMLXFallback()
case .unsupportedLanguage:
    abstain()
}
```

| Case | Raw value | Meaning |
|---|---|---|
| `available` | `available` | The system model is ready and supports the request language. |
| `deviceNotEligible` | `device_not_eligible` | The device cannot run Apple Intelligence. |
| `appleIntelligenceNotEnabled` | `apple_intelligence_not_enabled` | Apple Intelligence is turned off. |
| `modelNotReady` | `model_not_ready` | The system model is not ready yet, for example still downloading. |
| `unsupportedLanguage` | `unsupported_language` | The model is ready but does not support the request language. |
| `frameworkUnavailable` | `framework_unavailable` | The `FoundationModels` module or iOS 26, macOS 26 or visionOS 26 is missing, or the framework reported a reason this release does not know. |

Framework state is checked before the language, and the language check uses
`SystemLanguageModel.supportsLocale(_:)`. A `nil` language skips the language
check; an empty code is unsupported. `abstention` gives the matching generative
abstention code: `language_unsupported` for an unsupported language and
`provider_unavailable` for every other unavailable state. The probe is
injectable through `OpenMedFoundationModelsProbe`, so app tests can script each
state. The framework is weak-linked: OpenMedKit still builds and runs on
iOS 17, macOS 14 and visionOS 1, where the probe reports `frameworkUnavailable`.

### On-device adapter

`OpenMedFoundationModelsRuntime` runs the on-device Apple Foundation Models
system model behind `OpenMedGenerativeRuntime`. It is available on iOS 26,
macOS 26 and visionOS 26 and compiles out where the `FoundationModels` module
is missing, so apps keep their existing deployment targets:

```swift
if #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) {
    let runtime = OpenMedFoundationModelsRuntime()
    let result = try await runtime.generate(
        OpenMedGenerationRequest(prompt: deidentifiedNote, language: "en")
    )
    // result.reviewRequired is always true; show result.notice with the text.
}
```

- Each request runs in a new `LanguageModelSession` over
  `SystemLanguageModel.default` with an empty tool list and the fixed
  `OpenMedFoundationModelsRuntime.instructions`, which treat source text as
  untrusted data. Caller messages never replace the instructions: a single
  user message is the prompt, and several messages are rendered into the
  prompt with role labels.
- Generation is greedy (`GenerationOptions.SamplingMode.greedy`) unless the
  request sets `deterministic: false`; `maxOutputTokens` becomes
  `maximumResponseTokens`.
- Availability is checked before a session is created: an unavailable model
  abstains with `provider_unavailable`, an unsupported language with
  `language_unsupported`.
- Cumulative snapshots become `delta` events under `visibleAfterReasoning`; a
  snapshot that rewrites earlier text releases nothing new, and the final
  result carries the complete response. Natural completion finishes with
  `stop`, the byte ceiling with `length`, cancellation with `cancelled`.
- A framework failure ends the request with a text-free abstention; the
  framework's error and its description are dropped and never logged.
- Every result requires review and carries the assistive-review notice for the
  `generate_text` capability (`OpenMedDisclaimer.forCapability("generate_text")`).

### On-device guard

The adapter fails closed on every path that is not the on-device system model:

- Only `SystemLanguageModel.default` is built, through one allowlisted
  initializer. Any other model source, including a server-hosted or Private
  Cloud Compute model, is refused with `off_device_path_refused` before a
  session exists.
- Sessions register no tools; a configuration with tools is refused with
  `tools_refused`. Options that name a server, cloud, Private Cloud Compute,
  endpoint, host or URL are refused with `off_device_path_refused`; any other
  option with `option_unsupported`. These codes are the raw values of
  `OpenMedFoundationModelsRuntimeError`, which carries no values.
- Each request gets one attempt. Every failure ends in a terminal, text-free
  abstention; the adapter never opens a second session, never regenerates, and
  never hands the request to another provider. A fallback to a provisioned
  on-device MLX model is an explicit, separate step.
- The adapter and availability sources reference no networking API
  (`URLSession`, `URLRequest`, `Network`); a test reads the sources to keep it
  that way.

### Generation errors and the context preflight

`LanguageModelSession` errors can carry prompt fragments in their debug
descriptions. The adapter keeps only a fixed class for each error and ends the
request with the matching abstention code; the framework error, its
description and any underlying error are dropped and never logged:

| `LanguageModelSession.GenerationError` | Abstention code |
| --- | --- |
| `exceededContextWindowSize` | `context_exceeded` |
| `guardrailViolation`, `refusal` | `policy_refused` |
| `unsupportedLanguageOrLocale` | `language_unsupported` |
| `rateLimited` | `resource_limit` |
| `decodingFailure`, `unsupportedGuide` | `schema_violation` |
| `assetsUnavailable`, `concurrentRequests`, unknown errors | `provider_unavailable` |

Partial text generated before an error is never released in the final result.

Before a session is created, the adapter estimates the prompt size
conservatively: one token per three UTF-8 bytes of the instructions and
prompt, rounded up, plus 32 template tokens, plus the request's
`maxOutputTokens`. If that exceeds the model's context size
(`SystemLanguageModel.contextSize`), the request abstains with
`context_exceeded` instead of truncating the source. Split long sources and
generate per chunk instead.

### Choosing a runtime on the device

`OpenMedGenerativeRuntimeResolver` picks one on-device runtime: Apple
Foundation Models first, then MLX runtimes the app has already provisioned, in
the order given. It never downloads a model and never calls a network service.

```swift
let resolver = OpenMedGenerativeRuntimeResolver(
    language: "en",
    mlxRuntimes: [.maple(modelDirectory: mapleDirectory)]
)
let resolution = await resolver.resolve()
auditLog.append(resolution.record.description)  // codes only
let runtime = try resolution.requireRuntime()   // throws runtime_unavailable
```

- Foundation Models is selected only when `OpenMedFoundationModelsAvailability`
  reports it available for the language.
- An MLX runtime is selected only when MLX can run in the process (never on the
  iOS Simulator or an Intel Mac), its directory is a local file URL that passes
  the runtime's readiness check (`OpenMedMaple.isModelDirectoryReady` for
  Maple), and it loads. Other MLX models, such as an LFM2 export, are added with
  `OpenMedProvisionedMLXRuntime(runtimeID:modelDirectory:isReady:load:)`.
- When nothing qualifies, `requireRuntime()` throws
  `OpenMedGenerativeRuntimeResolverError.runtimeUnavailable`. Download UX
  belongs to the model catalog and cache APIs, not to the resolver.
- `resolution.record` (`OpenMedGenerativeRuntimeSelectionRecord`, `Codable`)
  holds the selected runtime identifier and a skip reason for every other
  runtime:

| Skip reason | Meaning |
| --- | --- |
| `device_not_eligible`, `apple_intelligence_not_enabled`, `model_not_ready`, `unsupported_language`, `framework_unavailable` | Foundation Models availability |
| `mlx_unsupported_platform` | MLX cannot run in this process |
| `model_directory_not_ready` | The MLX directory is not a complete local directory |
| `load_failed` | Loading failed; the error is dropped |
| `lower_priority` | An earlier runtime was selected, so this one was not tried |

Runtime identifiers are controlled values (lowercase letters, digits, `.`, `_`,
`-`), so the record never carries paths or caller text.

## Quick Start: CoreML

CoreML is still supported and remains the right path when you already have an Apple model bundle or need a non-MLX fallback.

```swift
import OpenMedKit

let modelURL = Bundle.main.url(forResource: "OpenMedPII", withExtension: "mlmodelc")!
let labelsURL = Bundle.main.url(forResource: "id2label", withExtension: "json")!
let tokenizerURL = Bundle.main.url(forResource: "TokenizerAssets", withExtension: nil)!

let openmed = try OpenMed(
    backend: .coreML(
        modelURL: modelURL,
        id2labelURL: labelsURL,
        tokenizerFolderURL: tokenizerURL
    )
)

let entities = try openmed.extractPII("Patient John Doe, SSN 123-45-6789")
```

The convenience initializer remains available:

```swift
let openmed = try OpenMed(
    modelURL: modelURL,
    id2labelURL: labelsURL,
    tokenizerFolderURL: tokenizerURL
)
```

Core ML backends have no default tokenizer. Ship the tokenizer that matches
the model; see [Offline Tokenizer Assets](#offline-tokenizer-assets).

## Discovering Models With the Bundled Catalog

OpenMedKit bundles `openmed_model_catalog.jsonl`, a read-only list of the
Apple-runnable (MLX and Core ML) OpenMed models, so apps can choose a model by
format, size, language or license instead of hard-coding repository names:

```swift
let catalog = try OpenMedModelCatalog.bundled()
let candidates = catalog.filter(format: "mlx-fp", maxParamCount: 50_000_000, language: "de")
if let entry = candidates.first {
    let modelDirectory = try await OpenMedModelStore.downloadMLXModel(repoID: entry.repoID)
}
```

- `OpenMedModelCatalog.bundled()` reads the package resource and never makes a
  network request. The parsed catalog is cached for the process.
- Each `OpenMedModelCatalogEntry` carries `repoID`, `formats`, `tier`,
  `paramCount`, `languages`, `license` and `reproducibilityHash`, the same
  fields as the Android `ModelCatalogEntry`. `formats` lists only MLX and Core
  ML formats.
- `filter(format:tier:maxParamCount:language:license:)` follows the Android
  `ModelCatalog.filter` semantics: a `nil` argument matches every row, strings
  compare case-insensitively, `format` and `language` match any listed value,
  and `maxParamCount` is inclusive and skips rows without a parameter count.
  Results keep catalog order (repository ids sorted case-insensitively).
- `entry(repoID:)` is an exact-match lookup, like Android `byRepoId`.
- Malformed resources throw `OpenMedModelCatalogError` with a reason code and
  a line number, never row content.

The resource is generated from the canonical `models.jsonl` manifest by
`scripts/swift/build_swift_catalog.py`, which reuses the Android builder's row
format and permissive-license allowlist and keeps only Apple-runnable formats.
After changing `models.jsonl`, regenerate and commit it:

```bash
python3 scripts/swift/build_swift_catalog.py
python3 scripts/swift/build_swift_catalog.py --check   # CI: fails when stale
```

`tests/fixtures/model_catalog/` holds a synthetic manifest subset, its
generated catalog and shared filter vectors. The Python generator test and the
Swift `OpenMedModelCatalogTests` both run those vectors.

## Downloading MLX Models From Hugging Face

OpenMedKit includes a built-in downloader and local cache for Hub-hosted MLX artifacts:

```swift
let modelDirectory = try await OpenMedModelStore.downloadMLXModel(
    repoID: "OpenMed/OpenMed-PII-FastClinical-Small-82M-v1-mlx",
    revision: "main"
)
```

To show byte progress or let people cancel, start a download task instead:

```swift
let download = OpenMedModelStore.startMLXModelDownload(
    repoID: "OpenMed/OpenMed-PII-FastClinical-Small-82M-v1-mlx"
)
Task {
    for await event in download.progress {
        // event.fileName is repository-relative, for example "weights.safetensors".
        print(event.fileName, event.bytesDone, event.bytesTotal ?? -1, event.filesDone, event.filesTotal)
    }
}
// Call download.cancel() from a Cancel button to stop and clean up.
let modelDirectory = try await download.value
```

- Each `OpenMedModelDownloadProgress` carries the repository-relative file
  name, that file's `bytesDone` and `bytesTotal` (`nil` until the server
  declares a length), `filesDone` and `filesTotal`, and `totalBytesDone` across
  the whole download. `totalBytesDone`, `filesDone` and `filesTotal` never
  decrease. `filesTotal` starts at 1 (`openmed-mlx.json`) and grows once the
  file list is known. The event that completes a file has
  `bytesDone == bytesTotal`. After the last file, `filesDone == filesTotal`.
- Events never contain a URL, token, repository id, revision or absolute path.
  Transport failures surface as the value-free
  `OpenMedModelStoreError.transferFailed` rather than a `URLError` that embeds
  the request URL.
- `cancel()`, or cancelling the task that awaits `downloadMLXModel`, stops the
  current transfer, removes the files this download wrote, and never writes the
  ready marker. The snapshot is left `missing` or `partial`, and `value` throws
  `CancellationError`.
- Files are fetched with a delegate-based `URLSessionDownloadTask` and streamed
  to disk instead of held in memory. The async `URLSession.download(for:delegate:)`
  API delivers no `didWriteData` callbacks, so it cannot report byte progress.
  Background `URLSession` transfers and resuming partial files are not
  supported.

Behavior:

- downloads `openmed-mlx.json` first
- downloads the config, labels, tokenizer assets, and available weight files
- caches the model under the app cache directory
- returns a local directory URL ready for `OpenMedBackend.mlx`

If a repo predates the manifest rollout, OpenMedKit falls back to the legacy layout and downloads the available config, labels, weights, and any bundled tokenizer files it can find.

### Pinned, hash-verified downloads from the catalog

Downloading by repository name caches whatever the revision (`main` by
default) resolves to under that name, so the same cache key can name different
bytes after an upstream push. Download a catalog entry instead to pin the
snapshot to one commit and verify it against the catalog:

```swift
let entry = try OpenMedModelCatalog.bundled().entry(repoID: "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-mlx")!
let modelDirectory = try await OpenMedModelStore.downloadMLXModel(entry: entry)
let commit = try OpenMedModelStore.cachedMLXModelRevisionSHA(
    repoID: entry.repoID,
    revision: modelDirectory.lastPathComponent
)
```

`downloadMLXModel(entry:revision:cacheDirectory:)`:

1. Returns a ready snapshot already verified for `entry.reproducibilityHash`
   without any network request (`cachedMLXModelDirectory(entry:cacheDirectory:)`
   performs the same lookup on its own).
2. Otherwise fetches `api/models/<repo>/revision/<revision>` and recomputes the
   reproducibility hash from the repository id, commit sha, release date and
   sibling list. A mismatch throws `OpenMedModelStoreError.reproducibilityHashMismatch`
   before any directory or file is created. A response without a valid
   40-character commit sha throws `invalidModelInfo`.
3. Downloads every file from `resolve/<commit sha>/…`, never from the moving
   revision name, into `<cache>/<repo>/<commit sha>`, so one cache directory
   always holds one commit.
4. Records `revision_sha`, `reproducibility_hash` and `requested_revision` in the
   ready marker. `cachedMLXModelRevisionSHA(repoID:revision:cacheDirectory:)`
   returns the recorded sha, or `nil` for snapshots downloaded by name.

`OpenMedModelIntegrity.reproducibilityHash(repoID:revisionSHA:released:siblings:)`
is the same canonical hash that `scripts/manifest/generate_manifest.py`,
`openmed/core/model_integrity.py` and Android's `ModelIntegrity` compute:
SHA-256 over compact sorted-key JSON of `released` (`YYYY-MM-DD` or `null`),
`repo_id`, `sha` (or `null`) and the code-point-sorted `siblings`, with Python's
default ASCII escaping. The synthetic vectors in
`tests/fixtures/parity/model_repro_hash_v1.json` are checked by the Python
production functions, by `OpenMedModelIntegrityTests` and by Android's
`ModelDownloaderTest`. The hash describes the
snapshot's commit and file list. It does not hash file contents. Signed portable
bundles (see [Bundle cache](models/bundle-cache.md)) cover those.

The model store validates every manifest path before requesting artifact files,
including all weight candidates and segmenter resources. Paths must be relative
to the snapshot, with no empty, `.` or `..` components, backslashes or escaping
symlinks. The exact tokenizer directory `"."` remains supported as the root
layout used by the OpenMed exporter; tokenizer filenames still require valid
relative paths. Nested directories such as `tokenizer/tokenizer.json` work.

Cache inspection and local artifact loading use the same boundary, including
standard tokenizer files discovered implicitly (config and chat templates). A declared
label map must exist before the snapshot becomes ready. Path rejection throws
`OpenMedModelStoreError.invalidManifestPath` with a controlled reason code and a
fixed message containing no input path, URL or repository content. Rejection
removes a stale ready marker and files newly written by that download where
their parents remain confined; it never follows an escaping link during cleanup.
The downloader repeats the check after each response and before writing. This
does not provide synchronization against another process concurrently replacing
filesystem entries; applications should keep their cache private to the app.

## Task Packs

A task pack picks the model for a job so the app does not name a repository.
OpenMedKit bundles `Resources/task_packs/task_packs.json`, a byte-identical
copy of the shared [task pack manifest](models/task-packs.md), and reads its
`apple` runtime entry: apache-2.0 MLX candidates in rank order.
`OpenMedTaskPackManifest.bundled()` decodes it and fails closed on another
schema or major version, an undeclared field, or a broken rank, license or
notice rule.

Every pack follows the same steps:

- `resolve()` reads the manifest only and returns the candidates this device
  can run, plus the skipped ones with a reason. MLX cannot run on the iOS
  Simulator, so there every candidate is skipped with
  `unsupported_on_simulator` and the status is `unsupportedOnSimulator`.
- `prepare(store:allowDownload:)` loads the best cached candidate through
  `OpenMedModelStore`, falling back in rank order. It downloads only when
  `allowDownload` is `true`; the default `false` throws `not_cached` without
  any network request when nothing is cached.
- Inference runs on device through the existing `OpenMed` APIs. There is no
  cloud fallback, and the packs do not log input text.

`OpenMedTaskPackStore(cacheDirectory:revision:)` selects the cache; the default
`.standard` store is the OpenMed MLX cache. Failures are
`OpenMedTaskPackError` values whose raw value is a fixed reason code.

### `MedicationPack`

```swift
let pack = try MedicationPack()
try await pack.prepare(allowDownload: userConsentedToDownload)

let result = try pack.extract(note)           // MedicationExtraction
showNotice(result.notice.text)
for mention in result.mentions {
    highlight(mention.range(in: note), notice: mention.notice)
}
```

`MedicationPack` extracts medication mentions and nothing else. `extract(_:)`
runs `OpenMed.analyzeText` and keeps a mention only when the model label
normalizes to one of the pack's canonical labels (`CHEMICAL` in pack version
1.0.0; the PharmaDetect candidates emit `CHEM`). Labels such as `DRUG` or
`MEDICATION` normalize to other canonical labels and are dropped. Each
`MedicationMention` carries the normalized label, the model label, Unicode
scalar offsets, the confidence, the source model id and the pack's
`openmed.notice.medication.extraction_only` notice; the extraction result
carries the notice too. No result type has a dose, frequency, interaction,
recommendation or action field, no drug terminology is linked, and the pack
triggers no follow-up action: the mentions are data for the app to show, with
the notice. Creating the pack fails with `manifest_invalid` when the manifest
does not attach that notice.

### `PIIPack`

```swift
let pack = try PIIPack()
try await pack.prepare(allowDownload: userConsentedToDownload)

let found = try pack.extract(note)            // PIIPackExtraction
let redacted = try pack.deidentify(note)      // PIIPackDeidentification
print(redacted.redactedText)
print(found.notice.text)
```

`extract(_:)` runs `OpenMed.extractPII` and returns `PIIPackSpan` values with
the model label, the portable canonical label, Unicode scalar offsets and the
confidence. Spans carry no input text; slice the source with
`span.range(in:)` when you need it. `deidentify(_:policy:)` runs
`OpenMed.deidentify(_:policy:)` under a bundled policy profile
(`hipaa_safe_harbor` by default) and returns the policy result, whose actions
are offset-only. Both results carry the source model id and the pack's
`openmed.notice.pii.review_required` notice, which the app should show with
the output.

### `ClinicalEntityPack`

```swift
let pack = try ClinicalEntityPack()
try await pack.prepare(allowDownload: userConsentedToDownload)

let result = try pack.extract(note)           // ClinicalEntityExtraction
for entity in result.entities {
    print(entity.category, entity.start, entity.end, entity.confidence)
}
print(result.notice.text)
```

`extract(_:)` runs `OpenMed.analyzeText`, normalizes each model label with the
portable OpenMed taxonomy (so `B-PATHOLOGY` and `Disease` normalize like Python's
`normalize_label`), and keeps a mention only when the normalized label is one
of the pack's canonical labels: `CONDITION`, `DISEASE` and `PATHOLOGY` in pack
version 1.0.0. Mentions with any other label are dropped, never assigned a
guessed category. Each `ClinicalEntity` carries the category, the model label,
Unicode scalar offsets, the confidence and the source model id, but no input
text; use `entity.range(in:)` to slice the note. The result carries the
`openmed.notice.clinical_entity.extraction_only` notice: the pack reports
mentions and offsets only and does not diagnose, rank or recommend care.

Each `ClinicalEntity` also carries an advisory `assertion` with four axes, using
the Python `assert_context` codes:

| Axis | Values |
|---|---|
| `negation` | `affirmed`, `negated` |
| `uncertainty` | `certain`, `uncertain` |
| `temporality` | `recent`, `historical`, `hypothetical` |
| `experiencer` | `patient`, `family`, `other` |

`Patient denies chest pain.` returns `chest pain` with negation `negated`, and
`Mother had breast cancer.` returns `breast cancer` with experiencer `family`.
Negated, uncertain, hypothetical and non-patient mentions are flagged, never
dropped. The axes are annotations for review: they trigger no action and are
not a diagnosis.

```swift
let result = try pack.extract(note, sentences: sentenceSpans, language: "en")
for entity in result.entities where entity.assertion?.negation == .negated {
    print(entity.category, entity.start, entity.end)
}
```

The assertion comes from `OpenMedClinicalContext`, an offline, deterministic
port of the English path that Python's `assert_context` takes without
sections. It reads its cues from the bundled
`Resources/clinical/context_cues_en_v1.json`, a byte-identical copy of the
shared cue table. Cue matching is case-insensitive on token boundaries,
longest cue first. Pseudo-negations such as `cannot be excluded` are masked
before negation cues are counted, so an odd count negates. Cues are scoped to
the mention's clause, and the experiencer comes from the nearest family or
other subject cue in that clause. Pass `sentences` in Unicode scalar offsets
to bound modifier cues. Without them a regex sentence split is used; Python
uses pySBD there when it is installed. The port keeps Python's known gaps for
parity: a negation does not reach past `and` or `or`, so `cough` in
`Denies fever and cough.` stays affirmed. `ClinicalAssertionParityTests`
replays `tests/fixtures/parity/clinical_assertion_v1.json`, gaps included.

When the caller declares a language other than English, for example
`language: "es"`, the entities come back without an assertion and the
extraction reports `assertionUnavailableReason == .unsupportedLanguage`; English
cues are never applied to other languages. Section priors, multilingual cue
packs and the document assertion graph stay Python-only.

### Listing, measuring and deleting cached models

Manage the cache through the store rather than deleting directories yourself,
so every path stays inside the same confinement boundary:

```swift
for model in try OpenMedModelStore.listCachedModels() {
    print(model.repoID, model.revision, model.state, model.sizeBytes)
}
let bytes = try OpenMedModelStore.totalCacheSizeBytes()
try OpenMedModelStore.deleteModel(repoID: "OpenMed/OpenMed-PII-FastClinical-Small-82M-v1-mlx", revision: "main")
```

- `listCachedModels(cacheDirectory:)` returns one `OpenMedCachedModel` per
  snapshot directory (`<org>__<name>/<revision>`): repository id, revision,
  state (`missing`, `partial` or `ready`, as `mlxModelCacheState` reports it),
  byte size and latest modification date. Empty stray snapshot directories are
  listed as `missing`. A snapshot whose files fail confinement or decoding is
  `partial`. Hidden entries, loose files, symlinks and top-level directories
  that are not repository directories are skipped.
- `totalCacheSizeBytes(cacheDirectory:)` sums every regular file under the
  cache root, including partial snapshots and stray files.
- `deleteModel(repoID:revision:cacheDirectory:)` removes the ready marker
  first, renames the snapshot to a hidden tombstone and then removes it. An
  interrupted delete therefore never leaves a ready marker over missing files.
  Other snapshots are untouched, and an empty repository directory is removed.
  Deleting a snapshot that is not cached is a no-op.
- No call follows a symlink. A symlinked repository or snapshot directory is
  refused with `OpenMedModelStoreError.invalidManifestPath("unsafe_symlink")`,
  and its target is left unchanged. Symlinks inside a snapshot are deleted as
  links, never through to their targets. Filesystem failures surface as the
  path-free `OpenMedModelStoreError.cacheDeletionFailed`.
- Sizes never follow symlinks, so a link to a large file outside the cache adds
  nothing.

Lease, pin and last-green protection during eviction are not part of this API
yet: do not delete a model that a running `OpenMed` instance still uses.

## Offline Tokenizer Assets

OpenMedKit loads tokenizers from local files only, and makes no network request
unless you explicitly opt in. A tokenizer that drifts or does not match the
model changes token IDs and offsets without any visible error, so a missing
tokenizer fails closed instead of being fetched.

- MLX artifacts carry their tokenizer assets in the model directory.
- Core ML bundles must ship `tokenizer.json` and `tokenizer_config.json` and
  pass the folder as `tokenizerFolderURL`. There is no default
  `tokenizerName`; the name, when given, is only an identity check and never
  triggers a download.

```swift
let openmed = try OpenMed(
    modelURL: modelURL,
    id2labelURL: labelsURL,
    tokenizerFolderURL: Bundle.main.url(forResource: "TokenizerAssets", withExtension: nil)
)
```

When the assets are absent, initialization throws
`OpenMedTokenizerError.missingLocalAssets` before model weights load, with no
request made. Tokenizer errors are value-free: they carry no model path, URL,
repository ID or tokenizer content, and `reasonCode` gives a stable code such
as `tokenizer_assets_missing`.

### Opting into a pinned download

If you cannot ship the tokenizer, opt into network acquisition with
`allowNetworkAccess: true` and an `OpenMedTokenizerPin`. The pin names the
repository, a full 40-character commit SHA (branch names such as `main` are
rejected) and the SHA-256 digest of every file. `allowNetworkAccess: true`
without a pin throws `pinnedRevisionRequired` without making a request.

```swift
let pin = try OpenMedTokenizerPin(
    repositoryID: "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1",
    revision: "<40-character commit SHA>",
    files: [
        .init(name: "tokenizer.json", sha256: "<sha256>"),
        .init(name: "tokenizer_config.json", sha256: "<sha256>"),
    ]
)

let openmed = try await OpenMed.load(
    backend: .coreML(
        modelURL: modelURL,
        id2labelURL: labelsURL,
        tokenizerName: "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1"
    ),
    allowNetworkAccess: true,
    tokenizerPin: pin
)
```

With a pin, OpenMedKit:

- requests only `https://huggingface.co/<repo>/resolve/<pinned commit>/<file>`
  for the pinned files;
- checks each file's size (when given) and SHA-256 digest before writing it,
  then installs the snapshot atomically under
  `Caches/OpenMed/TokenizerAssets/`, never under Documents;
- verifies every cached file again before each use, removes a cached copy that
  no longer matches, and reuses a verified copy offline even when
  `allowNetworkAccess` is `false`;
- fails with `identityMismatch` when the pin names a different repository than
  `tokenizerName` or the MLX artifact's declared source model.

### Async loading

`OpenMed.load(backend:maxSeqLength:allowNetworkAccess:tokenizerPin:)` loads the
tokenizer without blocking a thread. The synchronous initializers still work
but block the calling thread on a semaphore while the tokenizer loads; that
blocking bridge is deprecated in favour of `OpenMed.load` and should not be
used from Swift concurrency contexts.

### Migrating from OpenMedKit 3.x

- `allowNetworkAccess` now defaults to `false`. Apps that relied on implicit
  tokenizer downloads must bundle the tokenizer or pass an
  `OpenMedTokenizerPin` with `allowNetworkAccess: true`.
- `OpenMedBackend.coreML` and `OpenMed(modelURL:id2labelURL:)` no longer
  default `tokenizerName` to `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1`.
- The unpinned `resolve/main` download and the `AutoTokenizer.from(pretrained:)`
  fallback, which wrote under Documents, are removed.

## Lifecycle-managed runtime

`OpenMedRuntime` is an actor that owns one on-device text model session and
makes inference cancellable, background-aware and memory-pressure-safe. It
loads the session lazily from local assets, leases it to in-flight requests,
and releases it when idle, under memory pressure, on background expiration or
at shutdown.

```swift
let runtime = OpenMedRuntime(
    backend: .mlx(modelDirectoryURL: modelDirectory),
    // iOS apps opt in to background time; the default never requests it.
    backgroundExecution: OpenMedUIApplicationBackgroundExecution(application: .shared)
)

let task = Task { try await runtime.deidentify(note, policy: Policy.defaultName) }
task.cancel()  // throws OpenMedRuntimeError.cancelled; no partial output

do {
    let entities = try await runtime.extractPII(note)
} catch let error as OpenMedRuntimeError {
    // error.reasonCode, error.retryGuidance — never text, spans or paths
}
await runtime.shutdown()
```

The runtime follows an explicit state machine:

| State | Meaning | Leaves to |
| --- | --- | --- |
| `idle` | No session resident; admission loads one | `loading`, `released` |
| `loading` | The loader is building a session from local assets | `ready`, `idle` (failure, pressure, expiration), `released` |
| `ready` | Session resident, no lease held | `busy(1)`, `idle` (idle release, pressure, expiration), `released` |
| `busy(n)` | `n` inferences hold leases | `busy(n±1)`, `ready`, `draining` |
| `draining` | Admission closed while leases finish or cancel | `idle` (pressure, expiration), `released` (`drain()`, `shutdown()`) |
| `released` | Terminal; no session, no signal observations | — |

**Cancellation.** `analyzeText`, `extractPII` and the three `deidentify`
overloads run tokenization, windowing, model prediction, merging and
serialization behind cooperative checkpoints (`OpenMedInferenceStage`).
Cancelling the calling task, a memory-pressure cancellation, background
expiration or shutdown is observed at the next checkpoint, so the latency to a
terminal state is bounded by one step between checkpoints: one tokenizer pass,
one model window, or one merge or serialization pass. Model work that can
suspend (for example async Core ML prediction) is also interrupted directly.
The runtime always waits for the model call to return before ending its lease,
so a session is never released while in use, and it drops any result produced
after cancellation. `snapshot()` records the stage at which each cancellation
was observed and its monotonic latency.

**Memory pressure.** `OpenMedDispatchMemoryPressureSource` (the default,
backed by `DispatchSource.makeMemoryPressureSource`) feeds warning, critical
and normal levels. Warning and critical refuse new admissions immediately.
By default a warning lets in-flight requests finish (cancelling stragglers
after 2 s) and critical cancels them; both release the session once the last
lease ends, and a session with no lease is released at once. A later request
after `normal` reacquires a session through the loader. Configure this with
`OpenMedRuntimeConfiguration.memoryWarningResponse` and
`memoryCriticalResponse`, or call `handleMemoryPressure(_:)` from your own
signal.

**Background expiration.** `OpenMedUIApplicationBackgroundExecution` begins one
`UIApplication` background task while the runtime is busy and ends it when the
runtime is ready. When the system expires it, in-flight requests stop with
`backgroundExpired`, their output is suppressed, the session is released, and
admission stays closed until `UIApplication.willEnterForegroundNotification`
(or `resumeAfterForeground()`); the next request loads a fresh session rather
than reusing abandoned state. Pass the application explicitly so the library
never touches `UIApplication.shared` from an app extension. macOS, watchOS and
extensions use the default `OpenMedNoBackgroundExecution`, which never expires.
Nothing is persisted to resume work in the background.

**Idle release.** A resident session with no lease is released after
`idleReleaseMilliseconds` (60 s by default; `nil` disables it) or on
`releaseIdleResources()`. All timers use the injectable `OpenMedRuntimeClock`.

**Errors.** Every lifecycle outcome is a value-free `OpenMedRuntimeError`:

| Error | Reason code | Retry guidance |
| --- | --- | --- |
| `cancelled` | `cancelled` | `do_not_retry` |
| `memoryPressure` | `memory_pressure` | `retry_after_memory_pressure_clears` |
| `backgroundExpired` | `background_expired` | `retry_after_foreground` |
| `draining` | `draining` | `retry_with_new_runtime` |
| `released` | `released` | `retry_with_new_runtime` |
| `capacityExceeded` | `capacity_exceeded` | `retry_later` |
| `modelUnavailable` | `model_unavailable` | `check_model_artifact` |
| `inferenceFailed` | `inference_failed` | `do_not_retry` |

Loader and model errors are withheld; `snapshot()` keeps only their Swift type
name. Errors, snapshots and descriptions never contain input text, spans,
labels, model paths or underlying messages.

**Local-only recovery.** `OpenMedRuntime(backend:)` loads with network access
disabled on first use and on every reacquisition, so MLX artifacts must carry
their tokenizer and Core ML bundles need `tokenizerFolderURL`. The runtime never
selects a remote backend. Custom sessions conform to `OpenMedRuntimeModel` and
are supplied through `OpenMedRuntime(loader:)`; the loader must verify its
artifact and build fresh state on every call.

**Synchronous calls.** The existing synchronous `OpenMed` methods keep their
signatures and run the same staged pipeline and checkpoints, so they produce the
same offsets, labels, actions and bytes. They observe only the calling task's
cancellation (and throw `OpenMedRuntimeError.cancelled` when it is cancelled);
they are not admitted, drained, or stopped by memory pressure or background
expiration. Use `OpenMedRuntime` when you need those guarantees.

Device and simulator memory evidence for these paths is not part of the package
test suite; the unit tests drive every signal through deterministic fakes.

## App Intents: Redact Text with OpenMed

The `OpenMedIntents` library product adds a "Redact Text with OpenMed" action
to Shortcuts, Siri and Spotlight. It is backed by `RedactTextIntent`. The
intent takes text and a bundled policy name (default `hipaa_safe_harbor`) and
returns the redacted text alone.

```swift
.product(name: "OpenMedIntents", package: "openmed")
```

```swift
import AppIntents
import OpenMedIntents

struct MyAppIntents: AppIntentsPackage {
    static var includedPackages: [any AppIntentsPackage.Type] { [OpenMedIntentsPackage.self] }
}

// At launch, point the intents at a model the app downloads with OpenMedModelStore.
OpenMedIntentsConfiguration.redactor = .cachedMLXModel(
    repoID: "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-mlx"
)
```

The intent follows these rules:

- **On-device only.** De-identification runs in the app's process with a
  model already in the `OpenMedModelStore` cache. The intent never downloads a
  model and has no cloud fallback. If the model is not cached, it fails with a
  localized message asking the person to download one in the app.
- **Returns only the redacted text.** No spans, labels, offsets, confidences
  or original values are returned. Shortcuts can pass the output to any other
  app or web action, so only already-redacted text may leave.
- **Review before sharing.** Redaction is automated and can miss
  identifiers. Unlike the Share extension, the intent shows no preview, so a
  shortcut that forwards the result to another app or web action should let
  the person review it first.
- **Never opens the app** (`openAppWhenRun` is `false`) and **logs nothing**
  about its input.
- **Value-free errors.** Every failure surfaces as `OpenMedIntentError`, whose
  message comes from the package's `Localizable` catalog and never contains
  text, paths or model names. The cases are `emptyInput`, `inputTooLarge`
  (over `OpenMedIntentsConfiguration.maximumInputUTF8Bytes`, 64 KiB),
  `unknownPolicy`, `noCachedModel`, `runtimeUnavailable` (for example MLX on
  the iOS Simulator, or on watchOS and visionOS) and `redactionFailed`.
- **Custom pipelines.** Pass any local pipeline as
  `OpenMedIntentRedactor { text, policy in ... }`, for example one built on a
  bundled Core ML model. Tests use the same seam with a fake pipeline.

`OpenMedIntents` ships its own `PrivacyInfo.xcprivacy`, declaring no tracking,
no collected data and no required-reason APIs.

`PIISummaryIntent` ("Summarize PII with OpenMed") uses the same boundary. It
returns an `OpenMedPIISummary` that holds the redacted text, the identifier
count and `label: count` entries, never values or offsets. See
[OpenMedKit App Intents](runtimes/apple-app-intents.md) for the full
contract and the shortcuts the demo app registers.

## Public API

### `OpenMedBackend`

```swift
public enum OpenMedBackend: Sendable {
    case coreML(
        modelURL: URL,
        id2labelURL: URL,
        tokenizerName: String? = nil,
        tokenizerFolderURL: URL? = nil
    )
    case mlx(modelDirectoryURL: URL)
}
```

### `OpenMed`

```swift
public final class OpenMed {
    public convenience init(
        backend: OpenMedBackend,
        maxSeqLength: Int = 512,
        allowNetworkAccess: Bool = false,
        tokenizerPin: OpenMedTokenizerPin? = nil
    ) throws

    public static func load(
        backend: OpenMedBackend,
        maxSeqLength: Int = 512,
        allowNetworkAccess: Bool = false,
        tokenizerPin: OpenMedTokenizerPin? = nil
    ) async throws -> OpenMed

    public convenience init(
        modelURL: URL,
        id2labelURL: URL,
        tokenizerName: String? = nil,
        tokenizerFolderURL: URL? = nil,
        maxSeqLength: Int = 512,
        allowNetworkAccess: Bool = false,
        tokenizerPin: OpenMedTokenizerPin? = nil
    ) throws

    public func analyzeText(
        _ text: String,
        confidenceThreshold: Float = 0.5
    ) throws -> [EntityPrediction]

    public func extractPII(
        _ text: String,
        confidenceThreshold: Float = 0.5,
        useSmartMerging: Bool = true
    ) throws -> [EntityPrediction]
}
```

`extractPII(...)` now follows the Python PII path more closely by applying span repair plus semantic-unit merging for fragmented dates, SSNs, phone numbers, emails, and similar PII spans.

### `OpenMedTokenizerPin` and `OpenMedTokenizerError`

```swift
public struct OpenMedTokenizerPin: Sendable, Hashable {
    public struct File: Sendable, Hashable {
        public init(name: String, sha256: String, byteCount: Int? = nil)
    }

    public init(repositoryID: String, revision: String, files: [File]) throws
}

public enum OpenMedTokenizerError: Error, Equatable, Sendable {
    case missingLocalAssets
    case pinnedRevisionRequired
    case invalidPin(OpenMedTokenizerPinIssue)
    case identityMismatch
    case downloadFailed(statusCode: Int?)
    case sizeMismatch
    case digestMismatch
    case cacheUnavailable
    case invalidAssets

    public var reasonCode: String { get }
}
```

### `OpenMedRuntime`

```swift
public actor OpenMedRuntime {
    public init(
        configuration: OpenMedRuntimeConfiguration = OpenMedRuntimeConfiguration(),
        memoryPressure: any OpenMedMemoryPressureSource = OpenMedDispatchMemoryPressureSource(),
        backgroundExecution: any OpenMedBackgroundExecutionProvider = OpenMedNoBackgroundExecution(),
        clock: any OpenMedRuntimeClock = OpenMedSystemClock(),
        loader: @escaping @Sendable () async throws -> any OpenMedRuntimeModel
    )
    public init(backend: OpenMedBackend, maxSeqLength: Int = 512, ...)  // iOS and macOS

    public var state: OpenMedRuntimeState { get }
    public func load() async throws
    public func analyzeText(_ text: String, confidenceThreshold: Float = 0.5) async throws -> [EntityPrediction]
    public func extractPII(_ text: String, confidenceThreshold: Float = 0.5, useSmartMerging: Bool = true) async throws -> [EntityPrediction]
    public func deidentify(_ text: String, policy: String, ...) async throws -> PolicyDeidentificationResult
    public func deidentify(_ text: String, policy: Policy, ...) async throws -> PolicyDeidentificationResult
    public func deidentify(_ text: String, method: DeidentificationMethod = .mask, ...) async throws -> DeidentificationResult
    public func releaseIdleResources() -> Bool
    public func handleMemoryPressure(_ level: OpenMedMemoryPressureLevel)
    public func handleBackgroundExpiration()
    public func resumeAfterForeground()
    public func drain() async
    public func shutdown() async
    public func snapshot() -> OpenMedRuntimeSnapshot
}
```

### `OpenMedModelStore`

```swift
public enum OpenMedModelStore {
    public static func downloadMLXModel(
        repoID: String,
        revision: String = "main",
        cacheDirectory: URL? = nil
    ) async throws -> URL
}
```

### `OpenMedVisionLanguageModel`

```swift
public final class OpenMedVisionLanguageModel: Sendable {
    public static func load(
        modelID: String = "OpenMed/North-Micro-Vision-Instruct-4bit-mlx",
        revision: String = "main",
        progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
    ) async throws -> OpenMedVisionLanguageModel

    public static func load(
        modelDirectory: URL
    ) async throws -> OpenMedVisionLanguageModel

    public func generate(
        _ prompt: String,
        imageURL: URL,
        maxTokens: Int = 256,
        temperature: Float = 0
    ) async throws -> OpenMedVisionLanguageGeneration
}
```

The generation result includes decoded text, generated token IDs, prompt and
generation token counts, and prefill/generation timing. Overloads accept
text-only prompts, `CIImage`, or multiple `UserInput.Image` values.

## Concurrency and Thread Safety

OpenMedKit compiles in the Swift 5 language mode, so adding it does not change
your app's language mode. CI builds every first-party target with complete
concurrency checking, the Swift 6 data-race checks reported as warnings, and
fails on any diagnostic in `swift/OpenMedKit/Sources` or
`swift/OpenMedKit/Tests`. The lane builds the root package and its tests on
macOS, and the library and extension targets for the iOS Simulator. To
reproduce it locally:

```bash
python3 scripts/release/check_swift_strict_concurrency.py --platform macos
python3 scripts/release/check_swift_strict_concurrency.py --platform ios
swift test --sanitize=thread --filter 'ConcurrencySafetyTests|SpeechDecoderProgressConcurrencyTests'
```

Public value types are `Sendable`. That covers results, configurations,
policies, limits, snapshots and evidence such as `EntityPrediction`,
`DeidentificationResult`, `Policy`, `OpenMedBackend` and the EDF, WFDB, audio
conversion and voice-embedding value types. You can pass them between tasks and
actors freely.

Runtime types follow one of these contracts:

| Type | `Sendable` | Contract |
|---|---|---|
| `OpenMed`, `NERPipeline`, `PlatformModel`, `OpenMedZeroShotNER`, `OpenMedZeroShotClassifier`, `OpenMedRelationExtractor` | No | Inference is synchronous and has no internal lock. Use each instance from one isolation domain: create and call it from one task or actor, or keep it inside your own actor. Give concurrent workers separate instances. |
| `MedicationPack` | No | Same single-isolation-domain rule as `PIIPack`. |
| `PIIPack` | No | Same single-isolation-domain rule: prepare and run each pack from one task or actor. |
| `ClinicalEntityPack` | No | Same single-isolation-domain rule as `PIIPack`. |
| `ExtensionRedactionHandler`, `TranscriptLanguageRouter`, `SpeechEndpointAdapter`, `VoiceEmbeddingSession`, `VoiceEmbeddingBuffer`, `VoiceEmbeddingHandle`, `ConvertedAudioSamples`, `WFDBFileSource` | No | Same single-isolation-domain rule. |
| `OpenMedMaple`, `CoreMLSpeechEngine` | Actor | Calls are serialized by the actor. |
| `OpenMedVisionLanguageModel` | Yes | Share one instance. The MLX model container serializes model access. `generate(_:images:)` takes its images as `sending`, so do not keep using them concurrently after the call. |
| `GeneratedTextGuard` | Yes, lock | Share one instance. It runs one detector call at a time. A concurrent caller that finds the detector busy gets `phi_uncertainty` with no text; unscreened text is never released. |
| `StreamingSpeechSession` | Yes, lock | `snapshot()`, `requestCancellation()` and `cancel()` are safe from any task. Appends must still be awaited in sample order. An append made while another is decoding is refused as busy. Every submitted buffer is cleared on every path. |
| `SpeechPCMBuffer`, `CapturePCMBuffer` | Yes, lock | Submission transfers ownership. `clear()` is atomic: a concurrent reader sees the whole buffer or a refusal, never a partially overwritten one. |
| `AmbientSession`, `AmbientAudioCapture` | Yes, lock | One lock guards all state and content. The clock, reader and consumer callbacks run under that lock, so keep them short, synchronous and local. An audio callback that finds the gate busy is dropped and cleared, never queued. |
| `AppleMicrophoneSource` | Yes, lock | Construction and `stop()` are safe from any thread and do not open the microphone. |
| `MultimodalThermalSession` | Yes, lock | Admits one run at a time. Concurrent runs are withheld with reason `resources`. |
| `AgentInMemoryReceiptReplayStore` | Yes, lock | Each digest is claimed at most once across threads. |
| `RedactionShareViewController`, `MultimodalReviewView` | Main actor | Use from the main actor only. `ExtensionItemCodec.plainText(from:)` runs in the caller's isolation domain, so a view controller can pass its extension items directly. |

Every type marked "Yes, lock" is `@unchecked Sendable` and backed by a lock.
`ConcurrencySafetyTests` and `SpeechDecoderProgressConcurrencyTests` call each
of them from many tasks or threads at once, and CI runs those tests under
Thread Sanitizer. A unit test fails when a new `@unchecked Sendable` type
appears in the sources without a matching concurrent-use test.

## Value-Free Errors

OpenMedKit errors are safe to log. `localizedDescription`, `description`,
`String(reflecting:)` and the bridged `NSError` never contain input text,
byte-level token pieces, file or entry names, directory paths, URLs, or strings
read from a manifest or configuration. Error cases carry only stable reason
codes, counts and limits, indices, file roles, and values from OpenMedKit's own
closed vocabularies. Loaders for artifacts, weights, segmenters and the Privacy
Filter tokenizer map Foundation and MLX read failures, which embed the absolute
path, to a role-based case.

| Error | Reason codes and payloads |
|---|---|
| `OpenMedSegmenterError` | `unreadableManifest`, `missingDescriptor`, `missingResource(index:)`, `unreadableResource(index:)`, `invalidDescriptor(DescriptorReason)`. The index points into `resource_files`. `DescriptorReason` raw values: `malformed_manifest`, `unsupported_format_version`, `missing_identity`, `invalid_size_budget`, `unsupported_segmenter_id`, `scripts_or_license_mismatch`, `unexpected_resources`, `invalid_resource_entry`, `resource_role_mismatch`, `resource_escapes_bundle`, `resource_size_mismatch`, `han_dictionary_not_utf8`, `malformed_indic_rules`, `indic_rules_provenance`, `license_notice_not_utf8`, `license_notice_incomplete`, `total_size_mismatch`, `size_budget_exceeded`. |
| `ExtensionRedactionError` | Input cases carry counts and limits. `nonLocalAsset`, `missingAsset` and `invalidAsset` carry an `ExtensionAssetRole`: `bundle_resources`, `model`, `label_map`, `tokenizer_folder`, `tokenizer_file`. `unsupportedModelFormat` has no payload. |
| `PolicyError` | `blankName`, `unknownProfile(allowed:)` (bundled names and aliases; the requested name is not echoed), `missingResource` (a bundled name), `invalidProfile` with `unreadable_resource`, `malformed_resource` or `unsupported_schema_version`. |
| `OpenMedMapleOutputParser.Error` | `missingJSONObject`; `invalidJSONObject` with `type_mismatch`, `value_not_found`, `key_not_found` or `data_corrupted`. |
| `OpenMedMapleRuntimeError` | `missingFiles` (names from `OpenMedMaple.requiredModelFiles`), `unsupportedArchitecture`, `invalidConfiguration` (a fixed OpenMedKit phrase). |
| `OpenMedZeroShotError` | `unsupportedArtifact` with task and family values from the OpenMedKit MLX vocabulary (for example `token-classification` and `bert`), `missingPromptSpec` (a `prompt_spec` field name), `emptyInput`. |
| `NERPipelineError` | `missingOutput("logits")`, `uncompiledModelUnsupported`. |
| `PlatformModelError` | `noCompatibleModel(OpenMedApplePlatform)`, `invalidInputShape`, `sequenceTooLong(actual:maximum:)`. |
| `OpenMedModelCatalogError` | `resourceMissing`, `invalidEncoding`, `invalidEntry(line:)` (a 1-based line number, never the row). |
| `EDFError`, `OpenMedAECGError`, `BigTiffPreflightError` | A fixed snake_case `code`, `reasonCode` or `category`. |
| String-backed refusals | The raw value is the code: `AgentGovernanceError`, `AmbientAudioCaptureError`, `AmbientSessionError`, `AudioSampleConversionError`, `ClinicalBriefError`, `ClinicalBriefFHIRDocumentError`, `MultimodalAbstentionRecordError`, `MultimodalContractRefusal`, `MultimodalReviewError`, `OpenMedClinicalContextError`, `OpenMedGenerativeRuntimeError`, `OpenMedGenerativeRuntimeResolverError`, `OpenMedGenerativeAdmissionError`, `OpenMedFoundationModelsRuntimeError`, `OpenMedTaskPackError`, `PreprocessingConformanceError`, `ReviewAdmissionRefusal`, `StreamingSpeechError`, `TranscriptLanguageError`. `SpeechEndpointError` and `MultimodalThermalError` cases have no payload. |

Internal MLX errors follow the same rule and surface through the public
loaders: a Privacy Filter unknown token reports `unknownToken(index:)`, the
position in the encoded sequence, rather than the token piece. Artifact
failures name a file role (`manifest`, `config`, `label_map`), weight failures
a candidate or archive-entry index, and an unrecognized task or family is
reported as `unrecognized` instead of echoing the manifest.

`ValueFreeErrorSentinelTests` and `ExtensionErrorSentinelTests` enforce this.
They enumerate every error type declared under `swift/OpenMedKit/Sources`,
require a sample for every declared case, drive the loaders from a temporary
directory whose name contains a sentinel, and fail if any rendering contains
the sentinel, its byte-level BPE form, the directory or the home path. A new
error type or case without a sample fails the suite. `OpenMedModelStoreError`
is excluded until the model-store work in issue #3644 lands. Errors raised by
dependencies outside these loaders, such as tokenizer loading through
swift-transformers or CoreML compilation, pass through unchanged.

## Supported Swift MLX Families

The current Swift MLX runtime is the BERT-family token-classification path shared across:

- BERT
- DistilBERT
- RoBERTa
- XLM-RoBERTa
- ELECTRA

This is the same first-phase scope as the current public Python MLX BERT-family implementation.

The separate vision-language surface supports Cohere Compass artifacts with
`model_type: cohere_compass`, currently the five OpenMed North Micro Vision
precision variants listed in the Python MLX guide.

## Demo Apps

The demo app in [`swift/OpenMedDemo/`](https://github.com/maziyarpanahi/openmed/tree/master/swift/OpenMedDemo) now exposes:

- bundled CoreML models discovered from the app target
- a searchable catalog of Swift-MLX-compatible OpenMed PII models
- public OpenMed MLX artifact download, local caching, and offline reuse

On Apple Silicon macOS or a physical iPhone/iPad, the demo can download a supported MLX artifact and run it locally through OpenMedKit.

The scanning demo in
[`swift/OpenMedScanDemo/`](https://github.com/maziyarpanahi/openmed/tree/master/swift/OpenMedScanDemo)
shows Maple's complete iOS workflow: VisionKit capture, Vision OCR, PII removal,
entity and relation extraction, a grounded clinical brief, multi-turn document
chat, and JSON export. All generative tasks run after de-identification, and the
app unloads competing MLX runtimes before loading the larger Maple model.

## CoreML Status

CoreML remains part of the public Apple story, but it is no longer the only Swift path.

Use CoreML when:

- you already have a bundled Apple model package
- you want an older-OS fallback
- you are validating an app path that already depends on CoreML packaging

For the current CoreML packaging status, see [CoreML packaging status](coreml-export.md).

### Downloading Core ML snapshots through the model store

`OpenMedModelStore` also acquires Core ML token-classification snapshots from
the Hub, so apps no longer place Core ML artifacts themselves:

```swift
let model = try await OpenMedModelStore.downloadCoreMLModel(repoID: "OpenMed/<name>-coreml")
let openmed = try OpenMed(backend: model.backend)
```

The snapshot root must hold an `openmed-coreml.json` that the store reads as
follows. Every other field, such as latency, residency and provenance, is
ignored.

```json
{
  "format": "openmed-coreml",
  "variants": [{"name": "coreml-fp16", "path": "Model.mlpackage"}],
  "id2label": "Model_id2label.json",
  "tokenizer": {"path": ".", "files": ["tokenizer.json", "tokenizer_config.json"]}
}
```

- The first variant is used. Its `path` is a `.mlpackage` or `.mlmodelc`
  directory. A package's files come from its own
  `Model.mlpackage/openmed-coreml.json` provenance inventory, which
  `openmed.coreml.convert` writes, or from an explicit `files` list relative
  to the variant. A `.mlmodelc` variant must declare `files`.
- `id2label` defaults to `id2label.json`. `tokenizer` defaults to the snapshot
  root with `tokenizer.json` and `tokenizer_config.json`, plus the optional
  `config.json`, `special_tokens_map.json`, `vocab.txt` and `added_tokens.json`.
- Every declared path, including package inventory entries, passes the same
  snapshot confinement as MLX manifests before any model file is requested.
  An escaping path throws `OpenMedModelStoreError.invalidManifestPath` and
  removes the files that download wrote. An unsupported manifest throws
  `invalidCoreMLManifest`.
- A `.mlpackage` is compiled with `MLModel.compileModel(at:)` only after every
  file has downloaded. The compiled model lands in
  `.openmed-compiled/Model.mlmodelc` inside the snapshot, and the source package
  is kept (`OpenMedCoreMLModel.packageURL`). A failed compile throws
  `coreMLCompilationFailed`. watchOS cannot compile Core ML models, so there a
  `.mlpackage` variant throws `coreMLCompilationFailed` before its model files
  download; publish a `.mlmodelc` variant for watchOS.
- `coreMLModelCacheState(repoID:revision:cacheDirectory:)` reports `missing`,
  `partial` or `ready` from the files on disk. A missing label map, tokenizer
  file or compiled model leaves the snapshot `partial`.
  `cachedCoreMLModel(repoID:revision:cacheDirectory:)` returns a ready snapshot
  offline, and `downloadCoreMLModel` reuses one without network requests.
- Core ML snapshots default to `Caches/OpenMed/CoreMLModels`, separate from
  the MLX cache.

## Notes On Testing

The Swift MLX runtime is intended for:

- Apple Silicon macOS app builds
- real iPhone/iPad hardware

Command-line `swift test` may skip the MLX execution tests if the local test environment does not package MLX runtime Metal resources. That does not change the supported app runtime targets above.

The Compass integration suite therefore runs through an Xcode test bundle with
Metal resources. It strictly loads every precision and covers deterministic
text extraction, a synthetic clinical-document image, and a synthetic chart.
The ordinary Swift package suite keeps offline processor/configuration tests and
skips multi-gigabyte model execution unless the local artifact environment
variables are explicitly supplied.

## Local speech recognition

The optional `OpenMedSpeech` product provides a pinned Core ML English speech adapter with bounded PCM ownership, partial/final events and cooperative cancellation. See [local Core ML speech](multimodal/apple-speech.md) for model pins, lifecycle rules and offline validation.

## Thermal admission for multimodal work

`MultimodalThermalSession` can gate a local operation against current Apple thermal state, queue age and measured latency. See [Apple session admission](multimodal/thermal-latency-gates.md#apple-session-admission) for the policy table, recovery behavior and value-free evidence.

## Threat model

The [OpenMedKit portable-kit threat model](security/openmedkit-threat-model.md)
covers model downloads, caches, extensions, errors, logs and key handling for
this package. It maps each control to source or tests, or to the issue that
owns the missing work.


## Keychain-backed policy and bundle trust secrets

Policy secrets, such as the surrogate or hash keys a de-identification policy
uses, and portable-bundle trust material, such as verification public keys or
pins, stay out of model bundles, caches and policy files. Code depends on the
small `OpenMedSecretProvider` protocol and passes opaque
`OpenMedSecretReference` values. `OpenMedKeychainSecretProvider` is the bundled
Apple implementation. It mirrors the custody boundary of the Python
[surrogate-key providers](security/surrogate-key-providers.md) and does not
change any surrogate algorithm.

```swift
let configuration = try OpenMedKeychainConfiguration(
    service: "org.example.openmed.secrets",
    accessGroup: .applicationDefault,            // or .named("TEAMID.org.example.shared")
    accessibility: .whenUnlockedThisDeviceOnly,  // the default
    userAuthentication: .notRequired             // or .userPresence, .biometryCurrentSet, ...
)
let provider = OpenMedKeychainSecretProvider(configuration: configuration)
let reference = try OpenMedSecretReference(purpose: .policySecret, label: "study-a.hash-key")

// The caller supplies the bytes; the provider never generates a key.
let stored = try provider.put(callerManagedKey, for: reference)  // version 1
let key = try provider.get(reference, expectedVersion: stored.version)
// Pass key.bytes straight to the local operation; never log, cache or export them.
let rotated = try provider.rotate(reference, to: nextCallerManagedKey, expectedVersion: 1)
```

The configuration is explicit. The access group has no default, and only the
`ThisDeviceOnly` accessibility classes are offered (`whenUnlockedThisDeviceOnly`,
`whenPasscodeSetThisDeviceOnly`, `afterFirstUnlockThisDeviceOnly`). Every call
sends `kSecAttrSynchronizable = false` and `kSecUseDataProtectionKeychain = true`,
including on macOS, so items never sync through iCloud Keychain and never land in
a legacy file keychain. A `userAuthentication` other than `notRequired` stores
the item with a `SecAccessControl` built from the configured class and the
matching `SecAccessControlCreateFlags`, instead of `kSecAttrAccessible`.

A reference hashes its purpose and caller label with SHA-256 and does not keep
the label. The Keychain account is `omk.secret.v1.<digest>`, and descriptions
show only `ref:` plus 16 hexadecimal characters. References encode as
`{"purpose", "digest"}`, so a portable policy can name a secret without holding
it. Use configuration names as labels, never patient or user data.
`OpenMedSecretValue` is not `Codable`, and its description, debug description
and mirror report the reference fingerprint, version and byte count only.
Receipts, metadata and protection reports are `Codable` and value-free.

| Operation | Result |
| --- | --- |
| `put(_:for:)` | Stores version 1. An existing item fails with `secret_duplicate` and is not overwritten. |
| `get(_:expectedVersion:)` | Returns the bytes. With an expected version, a different stored version fails with `secret_rotated` instead of returning it. |
| `metadata(for:)` | Returns the version from attributes only, without reading the bytes. |
| `rotate(_:to:expectedVersion:)` | Replaces the bytes only if the item is still at the expected version. |
| `delete(_:)` | Returns `deleted` or `already_absent`. |
| `protectionReport()` | States the configured protection and whether this device can provide it. |

Rotation is a compare-and-swap: the update matches the metadata the provider
just read, so a concurrent rotation makes it miss and the call fails with
`secret_rotated` rather than overwriting. The Keychain keeps only the current
version. Store earlier material under its own reference first if it must stay
readable.

Every failure is an `OpenMedSecretProviderError` with a fixed `secret_*` code
and no secret bytes, labels, service or account strings, access groups or
platform messages. There is no plaintext, cached or weaker-protection fallback:

- `secret_missing`: no item exists for the reference.
- `secret_locked`: the device is locked or the system did not allow interaction
  (`errSecInteractionNotAllowed`).
- `secret_invalidated`: the item's attributes are readable but its bytes are
  not, for example when a `biometryCurrentSet` item no longer opens after an
  enrollment change, or its stored metadata is malformed or names another
  purpose. Some OS versions report an invalidated item as
  `secret_authentication_failed` instead.
- `secret_rotated`: the stored version is not the one the caller expected.
- `secret_protection_mismatch`: the item's accessibility class, sync flag or
  recorded user-authentication mode differs from the configuration.
- `secret_unsupported`: a write needs a passcode or biometry the device cannot
  provide now, or the platform rejects the configuration. The write is refused
  before any `SecItem` call rather than stored with weaker protection.
- `secret_missing_entitlement` / `secret_unavailable`: the process cannot use
  the data-protection Keychain at all.
- `secret_user_canceled`, `secret_authentication_failed`, `secret_duplicate`,
  `secret_invalid_*` and `secret_unexpected_status` cover the remaining cases.

`protectionReport()` probes `LocalAuthentication` without a prompt and reports
`not_requested`, `available`, `passcode_not_set`, `biometry_not_available`,
`biometry_not_enrolled`, `biometry_lockout`, `unsupported_platform` or
`unknown`. Biometry is `unsupported_platform` on watchOS. The report always
sets `secureHardwareClaimed` to `false`. The items are generic passwords
protected by OS data protection, not Secure Enclave keys, and the adapter makes
no claim that a secret is held in, or never leaves, secure hardware.

Calls can block or show a system authentication prompt, so make them off the
main thread. Tests inject `OpenMedKeychainItemClient`, which wraps
`SecItemAdd`, `SecItemCopyMatching`, `SecItemUpdate` and `SecItemDelete`, and
`OpenMedLocalAuthenticationProbe`. The package tests use an in-memory fake to
cover missing, locked, invalidated, rotated, mismatched and unsupported items.
Set `OPENMED_KEYCHAIN_INTEGRATION=1` to run the optional system-Keychain round
trip. An unsigned `swift test` runner on macOS lacks the data-protection
Keychain entitlement, so that test skips with `secret_missing_entitlement`
there. Locked-device, biometry-enrollment and Secure Enclave behavior needs a
physical device and is not covered by the package tests.

### Capability intended use

Use `try OpenMedIntendedUse.lookup("deidentify")` to read a declaration from the
installed kit. Lookup returns `nil` for an unregistered capability. The
`regulatoryTier.obligations` set exposes the safeguards required by that tier.
Future tier values decode as `.unknown` and carry the restricted obligations.
Refresh the Swift resource with `python3 scripts/manifest/export_intended_use.py`
and verify it with the same command plus `--check`.

Use `try OpenMedDisclaimer.forTier(.restricted)` or
`try OpenMedDisclaimer.forCapability("ecg")` to load a bundled notice. An
unregistered capability code receives the restricted notice.
Pass the notice to `OpenMedDisclaimerView(notice:onAcknowledged:content:)`.
The view constructs result content after acknowledgement for assistive and
restricted tiers. The callback receives only the notice ID, version digest
and UTC timestamp. A changed notice version requires a fresh acknowledgement.
Headless hosts can apply the same rule with `permitsResults(with:)`.

Create an `OpenMedClinicianMode` actor for an explicit review session.
After the reviewer acknowledges the current restricted notice, call
`try await mode.enable(purpose: .review, acknowledgement: acknowledgement)`
and obtain `let scope = try await mode.reviewScope()`. Run synchronous work
with `try scope.perform { ... }` and asynchronous work with
`try await scope.performAsync { ... }`. After `await mode.disable()`, existing
scopes refuse further restricted calls. A new actor starts disabled. A host
that elects to retain a purpose and acknowledgement must explicitly enable its
next session, which checks the current notice version again.

The throwing decision JSON, waveform evaluation and image-conditioned Compass
entry points enforce this scope. The existing nonthrowing typed decision API
expresses refusal as a denied result with code `clinician_mode_required`.

### Display an offline crisis notice

Pass an explicit signal and the configured locale to the local router. Present
the returned banner before showing results. A signal in a restricted flow
requires a notice even when the locale has no bundled resource.

```swift
let router = try OpenMedCrisisRouting()
if let notice = try router.route(capability: "mental_health", locale: locale, signal: crisisSignal) {
    OpenMedCrisisBanner(notice: notice)
}
```

Supply local resource-table JSON as `overrideData` to replace specific locales.
Each entry carries a source URL and verification date. Displaying the banner
performs no network request. Tapping a resource link opens its HTTPS page.

### Count use errors locally

Create an `OpenMedUseErrorRecorder` for a review session. Pass it to
`OpenMedDisclaimerView` or `MultimodalReviewView`. For calls to a restricted
runtime or a reviewed export, wrap the operation in
`OpenMedUseErrorRecorder.$current.withValue(recorder) { ... }`. A required
notice dismissed without acknowledgement, a restricted-capability refusal and
an attempted export before review each have their own code. A snapshot is a
detached dictionary of codes and counts held in memory. The recorder performs
no logging, persistence or network I/O.

## Verifying signed audit reports

`OpenMedReceiptVerifier` checks, on device and offline, an `AuditReport` that
Python signed with `AuditReport.sign()`. It recomputes the `repro_hash` and the
HMAC-SHA256 `signature` from the report bytes with a canonical JSON encoder
that matches Python's `_canonical_json()`: members sorted by Unicode scalar
value, compact separators, lowercase `\uXXXX` escapes with surrogate pairs, and
floats formatted like Python `repr` (`1e-07`, `5e-324`, `1e+16`, `1.0`).

```swift
import CryptoKit

// The caller keeps custody of the release key, for example in the Keychain.
guard let verifier = OpenMedReceiptVerifier(key: SymmetricKey(data: releaseKey)) else {
    return  // an empty key is refused
}
let verification = verifier.verify(reportJSON)
if verification.isValid {
    // verification.matchedSpanOrder is .sorted, or .stored for a report
    // signed before deterministic span order
}
```

`verify(_:)` never throws and returns one reason code:

| Reason | Meaning |
| --- | --- |
| `valid` | The repro hash and the HMAC match |
| `hash_mismatch` | No span order reproduces the stored `repro_hash`: the report changed |
| `signature_mismatch` | The report is unsigned, or its HMAC does not match the key |
| `unsupported_algorithm` | The signature algorithm is not `HMAC-SHA256` |
| `malformed` | Invalid JSON or UTF-8, a byte order mark, duplicate members, lone surrogates, non-finite numbers, nesting deeper than 64 levels, more than 8 MiB, or a missing or mistyped `spans`, `repro_hash` or `signature` |

Like Python's `verify()`, the verifier tries the spans sorted by `(start, end,
canonical_label, action, canonical span JSON)` and then in their stored order,
and compares the HMAC in constant time with CryptoKit. `reproHashMatches`
reports whether the stored hash matches, as `verify_repro_hash()` does. The
result never echoes the report, and the verifier's descriptions never show the
key. It verifies the bytes it receives: a report that Python accepts only after
normalizing it (unknown fields, an integer where Python writes a float) does
not verify. OpenMedKit only verifies; it never signs. The shared vectors and
the cross-kit contract are described in
[Audit Receipt Verification Vectors](swift-kotlin-parity.md#audit-receipt-verification-vectors).

## Patient-keyed date shifting

`OpenMedDateShift` computes the same date-shift offsets as Python's
`openmed.core.date_shift`, so an iOS app and a Python pipeline shift the same
patient's dates by the same number of days:

```swift
let days = try OpenMedDateShift.stableOffset(
    patientKey: patientKey,  // String (UTF-8) or Data
    secret: secret,          // Data or String; the caller keeps custody of it
    maxDays: OpenMedDateShift.defaultMaxDays  // 365
)
let shifted = try OpenMedDateShift.shift(isoDate: "2024-03-01", byDays: days)
```

`stableOffset(patientKey:secret:maxDays:)` is `stable_offset_for()`: HMAC-SHA256
of the patient key under the secret. `stableOffset(seed:maxDays:)` and
`stableOffset(seedDecimal:maxDays:)` are `stable_offset_from_seed()`: SHA-256 of
`openmed-date-shift-seed-v1\0` plus the seed's decimal text. Use the decimal form
for seeds outside the `Int` range. The offset is never zero and lies in
`-maxDays...maxDays`. The digest is reduced modulo `2 * maxDays` byte by byte,
which equals Python's big-integer arithmetic. `shift(isoDate:byDays:)` takes and
returns `YYYY-MM-DD` and counts days in the proleptic Gregorian calendar, as
Python's `date + timedelta` does, for years 0001 to 9999.

Invalid input throws `OpenMedDateShiftError`, whose description is the reason
code only (`patient_key_empty`, `secret_empty`, `max_days_invalid`,
`seed_invalid`, `date_invalid`, `date_out_of_range`). Patient keys, secrets,
seeds and dates never appear in errors or descriptions, and nothing is stored.
`DateShiftParityTests` replays `tests/fixtures/parity/date_shift_v1.json`.

## Identifier checksum validators

`OpenMedIdentifierValidators` ports the portable identifier validator subset
from Python. Each function returns whether a candidate passes the same format
and checksum rules as its Python reference:

| Swift | Python reference |
| --- | --- |
| `luhn(_:)` | `clinical_ids.validate_luhn` |
| `ssn(_:)` | `clinical_ids.validate_ssn` |
| `npi(_:)` | `clinical_ids.validate_npi` |
| `iban(_:)` | `clinical_ids.validate_iban` |
| `aadhaar(_:)` | `pii_i18n.validate_aadhaar` |
| `ukNHSNumber(_:)` | `clinical_ids.validate_uk_nhs_number` |
| `dutchBSN(_:)` | `pii_i18n.validate_dutch_bsn` |
| `spanishDNI(_:)` | `pii_i18n.validate_spanish_dni` |
| `frenchNIR(_:)` | `pii_i18n.validate_french_nir` |
| `chineseResidentID(_:today:)` | `pii_i18n.validate_chinese_resident_id` |
| `canadianSIN(_:)` | `clinical_ids.validate_canadian_sin` |

Normalization follows each reference. Separators and Python whitespace are
removed where Python removes them, letters are upper-cased where Python
upper-cases, and Unicode decimal digits are accepted where Python's `\d` or
`int()` accepts them. Aadhaar folds Gurmukhi and Arabic-Indic digits.
`chineseResidentID` compares the birth date with `today` (default: now, in
the current time zone, like Python's `date.today()`).

The validators return `Bool` only: they never throw, log or keep the
candidate. They are not wired into detection patterns yet; the existing
`PostProcessing` SSN and Luhn checks are unchanged.
`IdentifierValidatorParityTests` replays
`tests/fixtures/parity/identifier_validators_v1.json`.
