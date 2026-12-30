# Multimodal overview

OpenMed's local-first multimodal tools connect bounded media intake, document
extraction, redaction, waveform reading and evidence for human review. The
navigation follows a workflow from intake to review.

## Supported contracts and experimental surfaces

Here, **supported** means an implemented contract with the limits described in
its guide. It does not mean a provider, language, device or clinical use has been
qualified. Optional dependencies and caller-supplied local assets are required
where specified; no model weights or restricted datasets are bundled here.

| Surface | Available contract | Limits and experimental behavior |
| --- | --- | --- |
| Intake and preflight | Validated manifests, bounded type detection, resource limits and digest checks compose a deterministic accept/abstain report. | Acceptance is input-contract evidence, not a security approval or permission to run a clinical workflow. Missing evidence abstains. |
| Documents and PDF redaction | Format-specific extraction and redaction, source-offset projection, locally rendered redacted PDFs and fidelity checks. | Extraction is not redaction. A format's extraction guide does not promise an exporter. Scanned-page completeness needs separate OCR and residual-text review. |
| Images and OCR | Header and geometry checks, OCR word boxes, span projection and a local streaming Tesseract adapter. | OCR outputs remain **preview**. Confidence does not establish clinical correctness or identifier recall; selected-region pixel verification does not prove every identifier was selected. |
| DICOM | DICOM header and burned-in pixel redaction are listed in the [feature map](../feature-map.md); DICOM-SR provenance links findings to structural paths and offsets. | Provenance mapping does not interpret findings or copy DICOM values. Header redaction alone does not remove burned-in identifiers. |
| Waveforms | Bounded readers for [HL7 aECG](aecg-reader.md), [EDF and EDF+](edf-reader.md) and [WFDB ECG](wfdb-reader.md), with supported formats listed in each guide. | Sample windows, quality flags and interval candidates require review of their source evidence. |
| Audio | WAV metadata, ASR input-profile comparison, format summaries, resampling plans and bounded window plans. | These contracts do not transcribe, resample, downmix or qualify an ASR provider. Compatibility is a format statement only. |
| Video and provider evidence | Frame-sampling manifests and content-free provider-result envelopes. | A sampling manifest does not decode video; an envelope does not invoke or validate a provider. Model-driven interpretation and ambient clinical outputs remain experimental unless separately qualified with measured evidence. |
| Speech and ambient | Explicit [consent and capture state](ambient-session-policy.md), local speech providers, [retention controls](streaming/audio-retention.md) and cited [ambient drafts](streaming/ambient-note-evidence.md). | Configure the installed local provider and retention policy. Drafts and unresolved speaker roles require explicit review. |

## Start with the preflight pipeline

1. Declare an opaque asset reference and digest using [asset manifests](asset-manifests.md)
   and the relevant [manifest profile](manifest-profiles.md).
2. Run the [preflight report](preflight.md): manifest validation, bounded
   [media-type detection](media-type-detection.md), metadata-profile validation,
   [resource limits](asset-limits.md), then [digest verification](asset-digests.md).
3. Handle [abstention reasons](abstention-reasons.md) explicitly before decoding
   or invoking a provider. Missing evidence must not become acceptance. In
   particular, the current PDF manifest lacks raster geometry: PDF preflight
   still abstains for unevaluated pixel limits. The separate
   [PDF geometry preflight](pdf-geometry-preflight.md) describes geometry checks;
   it does not silently change the manifest contract.
4. Select the appropriate local extractor or provider explicitly. Keep source
   content in the protected processing path and retain only content-free
   [provider results](provider-results.md) and
   [processing summaries](processing-summaries.md) as audit evidence.

Preflight does not decode media, run a model or choose clinical thresholds.

## Documents and image redaction

For digital PDFs, begin with [reading order](pdf-reading-order.md), retain source
geometry, project the selected text spans back to the document and follow
[redacted PDF rendering and fidelity](pdf-redaction-fidelity.md). That guide
distinguishes image-only export from the path-based selectable-text contract
and documents each verification boundary.

For scans and images, check [orientation](image-orientation-preflight.md) and
[image geometry](image-geometry.md) before [OCR](ocr-streaming.md). Use
[box normalization](box-normalization.md) and
[page-rotation transforms](page-rotation.md) to preserve coordinate meaning.
Review OCR completeness, reading order and residual identifiers separately.
Extracted text, OCR output and rendered media remain sensitive data.

Other document formats have their own contracts: [email](email-ingestion.md),
[EPUB](epub-extraction.md), [ODT/ODF](odt-extraction.md), [RTF](rtf-extraction.md),
[PPTX](pptx-redaction.md) and [XLSX](xlsx-cell-redaction.md). For shared source
mapping, see [document adapter provenance](../document-adapter-provenance.md).

## DICOM and audio

Use [DICOM-SR provenance](dicom-sr-provenance.md) to bind an opaque finding
reference to its content-tree path and source offsets. It is an evidence-linking
aid; review the underlying protected source before relying on a finding.

For audio intake, begin with [WAV preflight](wav-preflight.md) and
[WAV metadata](wav-metadata.md), then compare an explicitly selected local
[ASR audio profile](asr-audio-profiles.md). Consult
[format summaries](audio-format-summaries.md),
[resampling plans](audio-resampling-plans.md) and
[window planning](audio-windows.md) without treating a plan as an executed
transformation. [Frame-sampling manifests](frame-sampling-manifests.md) provide
the corresponding reproducibility boundary for video.

## More intake and preflight references

- [Ordered batch preflight](batch-preflight.md): runs the preflight report over
  ordered manifests and keeps each asset's input position.
- [Preflight CLI](preflight-cli.md): runs bounded admission from the command
  line before a decoder or model is selected.
- [Synthetic preflight fixtures](preflight-fixtures.md): the bundled pack of
  minimal malformed PDF, image, DICOM and WAV headers with expected findings.
- [Synthetic malformed header fixtures](synthetic-malformed-fixtures.md):
  deterministic corruption fixtures for the document and medical-image refusals.
- [HEIF and M4A header preflight](iso-bmff-preflight.md): inspects ISO BMFF
  containers and reports that a decoder is required, without decoding.
- [Preflight JSON Schemas](json-schemas.md): JSON Schemas for manifests,
  batches, abstention records, summaries and provider result envelopes.

## More document and image references

- [Redaction mask lineage](redaction-mask-lineage.md): carries protected regions
  through affine, crop and raster stages, or rejects with no partial masks.
- [Native redaction export](native-redaction-export.md): OpenMedKit's Swift and
  Android export of a verified redaction result as a new flattened PDF.
- [Native document intake](native-document-intake.md): on-device page rendering
  and OCR that map each recognized region back to the original page.
- [PNG and JPEG header preflight](image-header-preflight.md),
  [BMP](bmp-header-preflight.md), [GIF](gif-header-preflight.md),
  [WebP](webp-header-preflight.md) and [TIFF](tiff-preflight.md): read declared
  image geometry from headers without decoding pixels.
- [Pixel PHI coverage gate](pixel-phi-coverage.md): checks decoded pixels
  against redaction masks and withholds the whole bundle on any failure.
- [OCR and VLM disagreements](ocr-vlm-disagreements.md): accepts only
  policy-permitted agreements and sends every other reading to review.
- [DICOM transfer-syntax preflight](dicom-transfer-syntax-preflight.md):
  classifies the declared transfer syntax before an imaging library is loaded.

## Body signals

Body-signal outputs are **non-diagnostic** and are for clinician or technician
review only. These contracts never supply disease labels or trigger a clinical
action. The [HL7 aECG](aecg-reader.md), [EDF and EDF+](edf-reader.md) and
[WFDB ECG](wfdb-reader.md) readers are listed in the table above.

- [DICOM ECG waveforms](dicom-ecg-waveforms.md): decodes a caller-supplied
  pydicom dataset locally, with no file reads or network calls.
- [ECG waveform contract](ecg-waveform-contract.md): normalizes caller-supplied
  ECG samples locally and deterministically under a versioned schema.
- [ECG lead identity and layout](ecg-lead-layout.md): compares observed lead
  labels, positions and timing with a declared layout and reports anomalies.
- [ECG signal quality](ecg-signal-quality.md): measures acquisition-quality
  indicators per lead against a versioned policy before any measurement.
- [ECG interval candidates](ecg-interval-candidates.md): derives candidate rate,
  PR, QRS and uncorrected QT timing, or a controlled abstention, for review.
- [ECG evidence windows](ecg-evidence-windows.md): ties each timing candidate to
  the original lead samples and fiducial brackets it came from.
- [ECG annotation privacy](ecg-annotation-privacy.md): plans and verifies
  redaction of ECG headers, annotations, filenames and rendered pages.
- [Non-ECG physiological waveforms](physiological-waveforms.md): the offline
  acquisition contract for PPG, respiration, pressure and capnography channels.
- [Body-signal model licenses](body-signal-model-licenses.md): records what
  upstream sources say about the licenses of candidate body-signal models.
- [Mandatory review notices](notices.md): the notice that every measurement,
  visual description and ambient draft carries in its result.

## Speech and ambient references

- [Speech endpoints](speech-endpoints.md): segments caller-owned mono audio with
  an injected local detector, without capture or ASR.
- [Apple audio capture](apple-audio-capture.md): binds an injected audio source
  to the ambient consent state machine before recording starts.
- [Local Core ML speech](apple-speech.md): the optional OpenMedKit product for a
  pinned English Core ML speech model on caller-supplied audio.
- [Offline MLX Whisper provider](offline-asr-provider.md): runs one local MLX
  Whisper model and releases finalized text only through the PHI screen.
- [ASR hallucination check](asr-hallucination-check.md): checks ASR segments
  against voice activity and provider statistics for text over silence or loops.
- [Transcript language routing](transcript-language-routing.md): combines the
  provider's language hypothesis with text-side identification before PHI detection.
- [Critical transcript token holds](transcript-holds.md): places confirmation
  holds on every statement that cites a risky token.
- [Ambient reviewer corrections](ambient-corrections.md): propagates reviewer
  corrections over finalized evidence and draft claims in memory.
- [Reviewed ambient FHIR export](ambient-fhir.md): projects reviewed note
  fixtures into a closed FHIR R4 document Bundle, with no EHR write.

## Batching and processing evidence

- [Document page batches](page-batches.md): plans reproducible page batches for
  offline OCR or VLM inference without reading content.
- [Asset batches](asset-batches.md): groups asset manifests into one versioned
  batch that is ordered, de-duplicated and summarized before any asset is opened.
- [Batch memory estimates](batch-memory-estimates.md): estimates decoded memory
  from manifests and plans to accept, split or reject a batch.
- [Content-free cache keys](cache-keys.md): derives a stable local cache key
  from processing metadata, with no content in the key.
- [Processing summary diffs](processing-diffs.md): compares two processing
  summaries without reopening assets or reading content.

## Providers, sessions and review

- [Local edge VLM provider](edge-vlm-provider.md): connects the edge-VLM contract
  to a local SmolVLM2 checkpoint through MLX, with screened draft output.
- [VLM preprocessing conformance](preprocessing-conformance.md): verifies
  decoded tiny RGB and RGBA arrays against the declared preprocessing.
- [Provider capability matrix](provider-capability-matrix.md): compares local
  provider declarations with asset-profile requirements before loading a provider.
- [Provider capability matrix schema](provider-capability-schema.md): the JSON
  Schema for the capability matrix output.
- [Thermal and latency gates](thermal-latency-gates.md): checks elapsed time,
  memory and thermal state before inference and before release.
- [Local runtime sessions](runtime-session.md): composes preflight, image
  providers and streaming ASR for application callers, with injected providers.
- [Generated text release guard](generated-text-guard.md): screens buffered VLM
  text for identifiers with a local detector before release.
- [Fused image-text evidence](fused-evidence-graphs.md): keeps pixel regions,
  OCR spans, metadata fields and fused claims distinct, with derivation links.
- [Cross-modal clock alignment](cross-modal-clock-alignment.md): maps audio,
  transcript, ECG and image evidence onto a common monotonic clock for review.
- [Local multimodal review](local-review.md): OpenMedKit's view for accepting,
  rejecting or deferring alternatives against the displayed evidence.
- [OpenMedKit evidence contracts](openmedkit-contracts.md): the versioned
  metadata projection shared by Python and OpenMedKit's multimodal packet.
- [Synthetic reference workflow](reference-workflow.md): one offline workflow
  from preflight to review, with no model weights or patient data.
- [Offline media task commands](inference-cli.md): CLI adapters for document
  processing, transcription and drafting over an injected local session.

## Privacy and review boundary

Keep providers offline and use permissively licensed or caller-supplied model
assets. No PHI workflow gains a cloud fallback; Apple Foundation Models paths
remain on-device only. Diagnostics and audit evidence must contain only controlled
codes, counts, offsets, opaque references and digests, never raw source payloads,
transcripts, identifiers, credentials or private paths. Opaque references must
not encode patient information.

Multimodal outputs are **non-diagnostic**. Require **explicit reviewer
confirmation** of the protected evidence before any consequential use. A format
verdict, OCR score, redaction check or provider-success envelope must never
auto-trigger a clinical decision or imply clinical validation. This overview
contains no sample PHI and makes no provider qualification or release claim.
