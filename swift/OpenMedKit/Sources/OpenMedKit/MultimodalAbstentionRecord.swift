import Foundation

/// Fixed refusal codes shared with `openmed.multimodal.abstention`; rejected values are never echoed.
public enum MultimodalAbstentionRecordError: String, Error, LocalizedError, Sendable, CaseIterable {
    case payloadInvalid = "payload_invalid"
    case fieldsInvalid = "fields_invalid"
    case schemaVersionUnsupported = "schema_version_unsupported"
    /// The record, or its reason code, needs a newer wire version than the reader accepts.
    case schemaVersionNewerThanReader = "schema_version_newer_than_reader"
    case stageUnsupported = "stage_unsupported"
    case reasonUnsupported = "reason_unsupported"
    case reasonNotValidForStage = "reason_not_valid_for_stage"
    /// The caller asked for a reader version that does not exist.
    case readerVersionUnsupported = "reader_version_unsupported"
    public var errorDescription: String? { rawValue }
}

/// Pipeline stage at which multimodal or generative processing stopped.
public enum MultimodalAbstentionStage: String, Sendable, CaseIterable {
    case preflight
    case decode
    case inference
    case postProcess = "post_process"
}

/// Stable, content-free reason why a pipeline declined to continue.
///
/// Mirrors Python's `AbstentionReason`, in the same order. Version 1 holds the
/// media, quality and provider codes, version 2 the consent, capture, language
/// and policy codes, and version 3 the codes for generated output. The provider
/// result vocabulary (`MultimodalAbstention`) is a separate, narrower set.
public enum MultimodalAbstentionReason: String, Sendable, CaseIterable {
    case unsupportedMedia = "unsupported_media"
    case malformedMedia = "malformed_media"
    case resourceLimit = "resource_limit"
    case lowQuality = "low_quality"
    case phiUncertainty = "phi_uncertainty"
    case speakerUncertainty = "speaker_uncertainty"
    case temporalInstability = "temporal_instability"
    case providerUnavailable = "provider_unavailable"
    case consentUnavailable = "consent_unavailable"
    case consentWithdrawn = "consent_withdrawn"
    case captureInterrupted = "capture_interrupted"
    case languageUnsupported = "language_unsupported"
    case languageUncertain = "language_uncertain"
    case policyRefused = "policy_refused"
    /// No generated claim is bound to source evidence.
    case insufficientEvidence = "insufficient_evidence"
    /// A generated claim cites nothing or cites outside the source.
    case unsupportedClaim = "unsupported_claim"
    /// Generation stopped inside a constrained structure.
    case schemaIncomplete = "schema_incomplete"
    /// Generated output failed strict schema validation.
    case schemaViolation = "schema_violation"
    /// The input does not fit the model's context window.
    case contextExceeded = "context_exceeded"
    /// No matching qualification evidence covers the provider.
    case providerUnqualified = "provider_unqualified"

    /// Wire version required by this code.
    public var schemaVersion: Int {
        switch self {
        case .consentUnavailable, .consentWithdrawn, .captureInterrupted,
            .languageUnsupported, .languageUncertain, .policyRefused:
            return 2
        case .insufficientEvidence, .unsupportedClaim, .schemaIncomplete,
            .schemaViolation, .contextExceeded, .providerUnqualified:
            return 3
        default:
            return 1
        }
    }

    /// Whether this is one of the version 3 codes for generated output.
    public var isGenerative: Bool { schemaVersion == 3 }

    /// Stages at which this code may be reported; version 3 codes are refused at preflight and decode.
    public var allowedStages: Set<MultimodalAbstentionStage> {
        switch self {
        case .unsupportedMedia, .consentUnavailable: return [.preflight]
        case .malformedMedia: return [.decode]
        case .resourceLimit, .consentWithdrawn: return [.preflight, .decode, .inference, .postProcess]
        case .lowQuality, .captureInterrupted: return [.decode, .inference, .postProcess]
        case .providerUnavailable: return [.preflight, .inference]
        case .languageUnsupported, .policyRefused: return [.preflight, .inference, .postProcess]
        case .phiUncertainty, .speakerUncertainty, .temporalInstability, .languageUncertain,
            .insufficientEvidence, .unsupportedClaim, .schemaIncomplete, .schemaViolation,
            .contextExceeded, .providerUnqualified:
            return [.inference, .postProcess]
        }
    }
}

/// Metadata-only explanation of where and why processing stopped.
///
/// The record carries a stage and a reason code only; there is no field for
/// prompts, generated text, OCR text, transcripts, paths or provider messages.
/// `fromJSON` performs the same checks in the same order as Python's
/// `AbstentionRecord.from_json`, so the shared vectors in
/// `tests/fixtures/multimodal/abstention_v3.json` produce the same records and
/// the same refusal codes on both runtimes.
public struct MultimodalAbstentionRecord: Sendable, Hashable {
    /// Wire version of the legacy media, quality and provider codes.
    public static let baselineSchemaVersion = 1
    /// Newest wire version this reader understands.
    public static let latestSchemaVersion = 3

    public let stage: MultimodalAbstentionStage
    public let reason: MultimodalAbstentionReason

    /// Wire version selected by the reason code.
    public var schemaVersion: Int { reason.schemaVersion }

    /// Creates a record when `reason` is valid for `stage`.
    public init(stage: MultimodalAbstentionStage, reason: MultimodalAbstentionReason) throws {
        guard reason.allowedStages.contains(stage) else {
            throw MultimodalAbstentionRecordError.reasonNotValidForStage
        }
        self.stage = stage
        self.reason = reason
    }

    /// Compact JSON with fixed key order, byte-identical to Python's `to_json()`.
    public func toJSON() -> Data {
        Data("{\"schema_version\":\(schemaVersion),\"stage\":\"\(stage.rawValue)\",\"reason\":\"\(reason.rawValue)\"}".utf8)
    }

    /// Parses a strict record.
    ///
    /// - Parameters:
    ///   - data: UTF-8 JSON object with exactly `schema_version`, `stage` and `reason`.
    ///   - maxSchemaVersion: Newest wire version the caller understands. A reader
    ///     pinned to an older version refuses newer records, and codes introduced
    ///     by a newer version, with `.schemaVersionNewerThanReader` instead of
    ///     relabelling them.
    /// - Throws: `MultimodalAbstentionRecordError`; the error never carries input.
    public static func fromJSON(_ data: Data, maxSchemaVersion: Int = latestSchemaVersion) throws -> MultimodalAbstentionRecord {
        guard (baselineSchemaVersion...latestSchemaVersion).contains(maxSchemaVersion) else {
            throw MultimodalAbstentionRecordError.readerVersionUnsupported
        }
        let parsed: AgentJSON
        do {
            parsed = try AgentJSON.parse(data, maximum: 65_536)
        } catch AgentGovernanceError.duplicateField {
            throw MultimodalAbstentionRecordError.fieldsInvalid
        } catch {
            throw MultimodalAbstentionRecordError.payloadInvalid
        }
        guard case .object(let fields) = parsed else { throw MultimodalAbstentionRecordError.payloadInvalid }
        guard Set(fields.keys) == ["schema_version", "stage", "reason"] else {
            throw MultimodalAbstentionRecordError.fieldsInvalid
        }
        guard case .integer(let version)? = fields["schema_version"] else {
            throw MultimodalAbstentionRecordError.schemaVersionUnsupported
        }
        guard version <= Int64(maxSchemaVersion) else {
            throw MultimodalAbstentionRecordError.schemaVersionNewerThanReader
        }
        guard case .string(let rawStage)? = fields["stage"], let stage = MultimodalAbstentionStage(rawValue: rawStage) else {
            throw MultimodalAbstentionRecordError.stageUnsupported
        }
        guard case .string(let rawReason)? = fields["reason"], let reason = MultimodalAbstentionReason(rawValue: rawReason) else {
            throw MultimodalAbstentionRecordError.reasonUnsupported
        }
        guard reason.schemaVersion <= maxSchemaVersion else {
            throw MultimodalAbstentionRecordError.schemaVersionNewerThanReader
        }
        guard version == Int64(reason.schemaVersion) else {
            throw MultimodalAbstentionRecordError.schemaVersionUnsupported
        }
        return try MultimodalAbstentionRecord(stage: stage, reason: reason)
    }
}
