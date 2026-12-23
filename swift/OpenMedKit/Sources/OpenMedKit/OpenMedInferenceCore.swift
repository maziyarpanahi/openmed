import Foundation

// MARK: - Stages and checkpoints

/// Cooperative-cancellation stages of a text inference.
///
/// Every stage boundary is a checkpoint. Cancellation requested while a stage
/// runs is observed at the next checkpoint, so the latency to a terminal
/// cancelled state is bounded by the longest single step between checkpoints:
/// one tokenizer pass, one model window, or one merge or serialization pass.
public enum OpenMedInferenceStage: String, Sendable, CaseIterable {
    case tokenization
    case windowing
    case modelPrediction = "model_prediction"
    case merging
    case serialization
}

/// A cooperative cancellation checkpoint handed to each inference stage.
///
/// A checkpoint created with `init()` observes only the calling task's
/// cancellation. Checkpoints issued by `OpenMedRuntime` additionally observe
/// runtime cancellation caused by memory pressure, background expiration or
/// shutdown.
public struct OpenMedInferenceCheckpoint: Sendable {
    let lease: OpenMedInferenceLease?

    /// Create a checkpoint that observes only the calling task's cancellation.
    public init() {
        self.lease = nil
    }

    init(lease: OpenMedInferenceLease) {
        self.lease = lease
    }

    /// Throw if the inference must stop before or during `stage`.
    ///
    /// - Throws: `OpenMedRuntimeError.cancelled` for task cancellation, or the
    ///   runtime reason (`memoryPressure`, `backgroundExpired`, `released`).
    public func check(_ stage: OpenMedInferenceStage) throws {
        if let lease {
            try lease.check(stage)
        } else if Task.isCancelled {
            throw OpenMedRuntimeError.cancelled
        }
    }
}

/// Lock-protected cancellation state for one admitted inference.
///
/// It holds only lifecycle facts: a reason code, a monotonic timestamp and a
/// stage name. It never stores input text, spans or model paths.
final class OpenMedInferenceLease: @unchecked Sendable {
    struct Cancellation: Equatable {
        let reason: OpenMedRuntimeError
        let requestedAtMilliseconds: UInt64
        let observedStage: OpenMedInferenceStage?
    }

    let id: UInt64
    private let clock: any OpenMedRuntimeClock
    private let probe: (@Sendable (OpenMedInferenceStage) -> Void)?
    private let lock = NSLock()
    private var reason: OpenMedRuntimeError?
    private var requestedAt: UInt64 = 0
    private var observedStage: OpenMedInferenceStage?
    private var interrupt: (@Sendable () -> Void)?

    init(
        id: UInt64,
        clock: any OpenMedRuntimeClock,
        probe: (@Sendable (OpenMedInferenceStage) -> Void)?
    ) {
        self.id = id
        self.clock = clock
        self.probe = probe
    }

    /// Request cancellation. The first reason wins; later calls are ignored.
    func cancel(_ reason: OpenMedRuntimeError) {
        let now = clock.nowMilliseconds()
        lock.lock()
        guard self.reason == nil else {
            lock.unlock()
            return
        }
        self.reason = reason
        requestedAt = now
        let interrupt = self.interrupt
        lock.unlock()
        interrupt?()
    }

    /// Install the action that interrupts suspended model work.
    func attachInterrupt(_ action: @escaping @Sendable () -> Void) {
        lock.lock()
        let alreadyCancelled = reason != nil
        if !alreadyCancelled { interrupt = action }
        lock.unlock()
        if alreadyCancelled { action() }
    }

    var cancellation: Cancellation? {
        lock.lock()
        defer { lock.unlock() }
        guard let reason else { return nil }
        return Cancellation(
            reason: reason,
            requestedAtMilliseconds: requestedAt,
            observedStage: observedStage
        )
    }

    func check(_ stage: OpenMedInferenceStage) throws {
        probe?(stage)
        if Task.isCancelled { cancel(.cancelled) }
        lock.lock()
        defer { lock.unlock() }
        guard let reason else { return }
        if observedStage == nil { observedStage = stage }
        throw reason
    }
}

/// Lock-protected set of in-flight leases, so platform signal handlers can
/// cancel work synchronously before the runtime actor processes the event.
final class OpenMedLeaseRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var leases: [UInt64: OpenMedInferenceLease] = [:]

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return leases.count
    }

    func insert(_ lease: OpenMedInferenceLease) {
        lock.lock()
        leases[lease.id] = lease
        lock.unlock()
    }

    func remove(_ lease: OpenMedInferenceLease) {
        lock.lock()
        leases[lease.id] = nil
        lock.unlock()
    }

    func cancelAll(_ reason: OpenMedRuntimeError) {
        lock.lock()
        let active = Array(leases.values)
        lock.unlock()
        for lease in active { lease.cancel(reason) }
    }
}

// MARK: - Model seam

/// How detected spans are merged into PII entities.
public enum OpenMedPIIMergeProfile: String, Sendable, CaseIterable {
    /// BIO token-classification models: semantic patterns may add or widen spans.
    case tokenClassification = "token_classification"
    /// Span-decoding models such as the Privacy Filter: keep model spans and
    /// never add semantic-only matches or widen labels.
    case modelSpansOnly = "model_spans_only"
}

/// A loaded, verified text model session owned by an `OpenMedRuntime`.
///
/// The runtime calls `predictEntities(in:checkpoint:)` only while it holds an
/// active lease on the session, never after it has released the session, and
/// by default never concurrently. Implementations should call
/// `checkpoint.check(_:)` at least at the tokenization, windowing and
/// model-prediction stages, and between model windows.
public protocol OpenMedRuntimeModel: AnyObject, Sendable {
    /// The merge behaviour applied to this model's detections.
    var mergeProfile: OpenMedPIIMergeProfile { get }

    /// Tokenize, window and run the model, returning raw entity predictions
    /// before confidence filtering, with Unicode scalar offsets into `text`.
    func predictEntities(
        in text: String,
        checkpoint: OpenMedInferenceCheckpoint
    ) async throws -> [EntityPrediction]

    /// Release process-wide caches after the runtime dropped its final
    /// reference to a session of this type. The default does nothing.
    static func releaseUnreferencedCaches()
}

extension OpenMedRuntimeModel {
    /// Default: token-classification merging.
    public var mergeProfile: OpenMedPIIMergeProfile { .tokenClassification }

    /// Default: nothing to release.
    public static func releaseUnreferencedCaches() {}
}

// MARK: - Shared staged core

/// Post-model stages shared by the synchronous `OpenMed` APIs and the
/// lifecycle-managed `OpenMedRuntime`, so both produce identical offsets,
/// labels, actions and result bytes for the same model detections.
enum OpenMedInferenceCore {
    static func applyConfidenceThreshold(
        _ entities: [EntityPrediction],
        _ confidenceThreshold: Float
    ) -> [EntityPrediction] {
        entities.filter { $0.confidence >= confidenceThreshold }
    }

    static func mergePII(
        _ entities: [EntityPrediction],
        text: String,
        useSmartMerging: Bool,
        profile: OpenMedPIIMergeProfile,
        checkpoint: OpenMedInferenceCheckpoint
    ) throws -> [EntityPrediction] {
        try checkpoint.check(.merging)
        let repairedEntities = PostProcessing.repairEntitySpans(entities, text: text)
        guard useSmartMerging else {
            return repairedEntities
        }
        try checkpoint.check(.merging)
        switch profile {
        case .modelSpansOnly:
            return PostProcessing.mergePIIEntities(
                repairedEntities,
                text: text,
                useSemanticPatterns: true,
                preferModelLabels: true,
                allowSemanticOnlyMatches: false,
                allowSemanticLabelExpansion: false
            )
        case .tokenClassification:
            return PostProcessing.mergePIIEntities(
                repairedEntities,
                text: text,
                useSemanticPatterns: true,
                preferModelLabels: true
            )
        }
    }

    static func policyResult(
        _ text: String,
        entities: [EntityPrediction],
        policy: Policy,
        checkpoint: OpenMedInferenceCheckpoint,
        receiptOptions: OpenMedReceiptOptions = .unsigned
    ) throws -> PolicyDeidentificationResult {
        try checkpoint.check(.serialization)
        let result = try OpenMedRedaction.deidentify(
            text,
            entities: entities,
            policy: policy,
            receiptOptions: receiptOptions
        )
        try checkpoint.check(.serialization)
        return result
    }

    static func methodResult(
        _ text: String,
        entities: [EntityPrediction],
        method: DeidentificationMethod,
        checkpoint: OpenMedInferenceCheckpoint,
        receiptOptions: OpenMedReceiptOptions = .unsigned
    ) throws -> DeidentificationResult {
        try checkpoint.check(.serialization)
        let deidentifiedText = OpenMedRedaction.deidentifiedText(
            text,
            entities: entities,
            method: method
        )
        let result = DeidentificationResult(
            originalText: text,
            deidentifiedText: deidentifiedText,
            piiEntities: entities.map { DeidentificationResult.PIIEntityRecord(entity: $0, action: method.rawValue) },
            method: method.rawValue,
            timestamp: Date(),
            metadata: [:],
            receiptOptions: receiptOptions
        )
        try checkpoint.check(.serialization)
        return result
    }
}

// MARK: - Redaction

/// Policy and method redaction shared by every OpenMedKit text surface.
enum OpenMedRedaction {
    /// Apply ``policy`` to ``entities`` through the shared policy engine.
    ///
    /// Offsets in the returned actions are Unicode scalar offsets into the
    /// original ``text``. ``surrogateKey`` keys deterministic surrogates.
    static func deidentify(
        _ text: String,
        entities: [EntityPrediction],
        policy: Policy,
        surrogateKey: Data? = nil,
        receiptOptions: OpenMedReceiptOptions = .unsigned
    ) throws -> PolicyDeidentificationResult {
        let textLength = PostProcessing.unicodeScalarCount(in: text)
        let detections =
            try entities
            .compactMap { $0.snappedToGraphemeBoundaries(in: text) }
            .filter { $0.start >= 0 && $0.end > $0.start && $0.end <= textLength }
            .map { entity in
                PolicyDetection(
                    label: entity.label,
                    start: entity.start,
                    end: entity.end,
                    confidencePPM: try KitParity.confidencePPM(entity.confidence)
                )
            }
        let outcome = try PolicyEngine.decide(
            policy: policy,
            text: text,
            detections: detections,
            surrogateKey: surrogateKey
        )
        return policyResult(text, outcome: outcome, policy: policy, receiptOptions: receiptOptions)
    }

    /// The public result of one policy engine run, with its receipt.
    static func policyResult(
        _ text: String,
        outcome: PolicyDecisionResult,
        policy: Policy,
        receiptOptions: OpenMedReceiptOptions
    ) -> PolicyDeidentificationResult {
        let actions = outcome.result.spans.map { span in
            DeidentifiedSpanAction(
                label: span.label,
                canonicalLabel: span.canonicalLabel,
                action: PolicyAction(rawValue: span.action) ?? .mask,
                start: span.start,
                end: span.end,
                confidence: Float(span.confidencePPM ?? 0)
                    / Float(KitParity.confidenceScale),
                replacement: span.replacement,
                evidence: OpenMedEvidenceRef.processTextLocator(
                    in: text,
                    start: span.start,
                    end: span.end
                ).map { [$0] } ?? []
            )
        }
        let receipt = OpenMedPolicyReceipt.deidentification(
            originalText: text,
            deidentifiedText: outcome.result.deidentifiedText,
            spans: outcome.result.spans.map { ($0.canonicalLabel, $0.action) },
            method: nil,
            policy: OpenMedPolicyReceipt.receiptPolicy(for: policy),
            options: receiptOptions
        )
        return PolicyDeidentificationResult(
            redactedText: outcome.result.deidentifiedText,
            policyName: policy.name,
            actions: actions,
            receipt: receipt
        )
    }

    static func deidentifiedText(
        _ text: String,
        entities: [EntityPrediction],
        method: DeidentificationMethod
    ) -> String {
        var redacted = text
        for entity in entities.sorted(by: { $0.start > $1.start }) {
            guard
                let range = PostProcessing.scalarRange(
                    in: redacted,
                    start: entity.start,
                    end: entity.end
                )
            else {
                continue
            }
            redacted.replaceSubrange(
                range,
                with: replacementText(for: entity, method: method)
            )
        }
        return redacted
    }

    private static func replacementText(
        for entity: EntityPrediction,
        method: DeidentificationMethod
    ) -> String {
        switch method {
        case .mask:
            return "[\(entity.entityType.uppercased())]"
        case .remove:
            return ""
        }
    }
}
