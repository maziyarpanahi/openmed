import Foundation

/// Redaction methods currently supported by OpenMedKit de-identification.
public enum DeidentificationMethod: String, Codable, Equatable, Sendable {
    case mask
    case remove
}

/// De-identification output encoded with the Python `DeidentificationResult.to_dict()`
/// schema: snake_case top-level keys and `pii_entities` records containing
/// `text`, `label`, `entity_type`, `start`, `end`, `confidence`, `action` and
/// `evidence`. Entity offsets use half-open Unicode scalar coordinates and are
/// normalized to extended-grapheme boundaries when the result is initialized.
///
/// Each record's `evidence` is a list of ``OpenMedEvidenceRef`` locators: the
/// initializer attaches one `text_span` locator for the record's range, keyed
/// with a per-process key so the digest never reveals the covered text. A
/// stored 4.x result whose `evidence` is a free-form mapping decodes with an
/// empty list.
///
/// Every result also carries a value-free ``receipt`` (`receipt` in JSON),
/// built from the method and the span counts by canonical label and action.
/// Results from ``OpenMed`` and ``OpenMedRuntime`` follow their receipt
/// options: with a key, the receipt has keyed input and output digests and an
/// HMAC-SHA256 signature. A stored result without a receipt decodes with an
/// unsigned one rebuilt from its records.
public struct DeidentificationResult: Codable, Equatable, Sendable {
    /// A single PII entity record in the Python-compatible export schema.
    public struct PIIEntityRecord: Codable, Equatable, Sendable {
        public let text: String
        public let label: String
        public let entityType: String
        public let start: Int
        public let end: Int
        public let confidence: Float
        public let action: String
        /// `EvidenceRef` locators for this record; see ``DeidentificationResult``.
        public let evidence: [OpenMedEvidenceRef]

        /// Creates a record without evidence; ``DeidentificationResult``
        /// attaches the text locator when it normalizes the record.
        public init(
            text: String,
            label: String,
            entityType: String? = nil,
            start: Int,
            end: Int,
            confidence: Float,
            action: String
        ) {
            self.init(
                text: text,
                label: label,
                entityType: entityType,
                start: start,
                end: end,
                confidence: confidence,
                action: action,
                evidence: []
            )
        }

        private init(
            text: String,
            label: String,
            entityType: String?,
            start: Int,
            end: Int,
            confidence: Float,
            action: String,
            evidence: [OpenMedEvidenceRef]
        ) {
            self.text = text
            self.label = label
            self.entityType = entityType ?? label
            self.start = start
            self.end = end
            self.confidence = confidence
            self.action = action
            self.evidence = evidence
        }

        public init(entity: EntityPrediction, action: String) {
            self.init(
                text: entity.text,
                label: entity.label,
                entityType: entity.entityType,
                start: entity.start,
                end: entity.end,
                confidence: entity.confidence,
                action: action
            )
        }

        fileprivate func snappedToGraphemeBoundaries(
            in source: String
        ) -> PIIEntityRecord {
            let snapped = PostProcessing.snapScalarSpanToGraphemeBoundaries(
                start: start,
                end: end,
                in: source
            )
            return PIIEntityRecord(
                text: PostProcessing.scalarSubstring(
                    source,
                    start: snapped.start,
                    end: snapped.end
                ),
                label: label,
                entityType: entityType,
                start: snapped.start,
                end: snapped.end,
                confidence: confidence,
                action: action,
                evidence: OpenMedEvidenceRef.processTextLocator(
                    in: source,
                    start: snapped.start,
                    end: snapped.end
                ).map { [$0] } ?? []
            )
        }

        private enum CodingKeys: String, CodingKey {
            case text
            case label
            case entityType = "entity_type"
            case start
            case end
            case confidence
            case action
            case evidence
        }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.text = try container.decode(String.self, forKey: .text)
            self.label = try container.decode(String.self, forKey: .label)
            self.entityType = try container.decode(String.self, forKey: .entityType)
            self.start = try container.decode(Int.self, forKey: .start)
            self.end = try container.decode(Int.self, forKey: .end)
            self.confidence = try container.decode(Float.self, forKey: .confidence)
            self.action = try container.decode(String.self, forKey: .action)
            // Results written before 5.0 have no evidence or a free-form mapping.
            self.evidence =
                container.contains(.evidence)
                ? try OpenMedEvidenceRef.decodeContractEvidence(from: container, forKey: .evidence).refs : []
        }
    }

    public let originalText: String
    public let deidentifiedText: String
    public let piiEntities: [PIIEntityRecord]
    public let method: String
    public let timestamp: Date
    public let numEntitiesRedacted: Int
    public let metadata: [String: String]
    /// The value-free policy receipt; see ``DeidentificationResult``.
    public let receipt: OpenMedPolicyReceipt

    /// Creates a result with an unsigned receipt.
    public init(
        originalText: String,
        deidentifiedText: String,
        piiEntities: [PIIEntityRecord],
        method: String,
        timestamp: Date = Date(),
        metadata: [String: String] = [:]
    ) {
        self.init(
            originalText: originalText,
            deidentifiedText: deidentifiedText,
            piiEntities: piiEntities,
            method: method,
            timestamp: timestamp,
            metadata: metadata,
            receiptOptions: .unsigned
        )
    }

    /// Creates a result whose receipt follows `receiptOptions`.
    init(
        originalText: String,
        deidentifiedText: String,
        piiEntities: [PIIEntityRecord],
        method: String,
        timestamp: Date,
        metadata: [String: String],
        receiptOptions: OpenMedReceiptOptions
    ) {
        self.originalText = originalText
        self.deidentifiedText = deidentifiedText
        let normalizedEntities = piiEntities.map {
            $0.snappedToGraphemeBoundaries(in: originalText)
        }
        self.piiEntities = normalizedEntities
        self.method = method
        self.timestamp = timestamp
        self.numEntitiesRedacted = normalizedEntities.count
        self.metadata = metadata
        self.receipt = Self.receipt(
            originalText: originalText,
            deidentifiedText: deidentifiedText,
            records: normalizedEntities,
            method: method,
            options: receiptOptions
        )
    }

    /// The receipt of a method result: spans counted by the portable canonical
    /// label of each record's detector label, and by the record's action.
    static func receipt(
        originalText: String,
        deidentifiedText: String,
        records: [PIIEntityRecord],
        method: String,
        options: OpenMedReceiptOptions
    ) -> OpenMedPolicyReceipt {
        OpenMedPolicyReceipt.deidentification(
            originalText: originalText,
            deidentifiedText: deidentifiedText,
            spans: records.map { (Policy.canonicalLabel(for: $0.label), $0.action) },
            method: method,
            policy: nil,
            options: options
        )
    }

    public init(
        originalText: String,
        deidentifiedText: String,
        entities: [EntityPrediction],
        method: String,
        timestamp: Date = Date(),
        metadata: [String: String] = [:],
        action: String? = nil
    ) {
        let entityAction = action ?? method
        self.init(
            originalText: originalText,
            deidentifiedText: deidentifiedText,
            piiEntities: entities.map {
                PIIEntityRecord(entity: $0, action: entityAction)
            },
            method: method,
            timestamp: timestamp,
            metadata: metadata
        )
    }

    public func encode(prettyPrinted: Bool = false) throws -> Data {
        let encoder = JSONEncoder()
        var formatting: JSONEncoder.OutputFormatting = [.sortedKeys]
        if prettyPrinted {
            formatting.insert(.prettyPrinted)
        }
        encoder.outputFormatting = formatting
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(self)
    }

    public func toJSON(prettyPrinted: Bool = false) throws -> String {
        String(decoding: try encode(prettyPrinted: prettyPrinted), as: UTF8.self)
    }

    private enum CodingKeys: String, CodingKey {
        case originalText = "original_text"
        case deidentifiedText = "deidentified_text"
        case piiEntities = "pii_entities"
        case method
        case timestamp
        case numEntitiesRedacted = "num_entities_redacted"
        case metadata
        case receipt
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.originalText = try container.decode(String.self, forKey: .originalText)
        self.deidentifiedText = try container.decode(String.self, forKey: .deidentifiedText)
        self.piiEntities = try container.decode([PIIEntityRecord].self, forKey: .piiEntities)
        self.method = try container.decode(String.self, forKey: .method)
        self.timestamp = try container.decode(Date.self, forKey: .timestamp)
        self.numEntitiesRedacted = try container.decode(Int.self, forKey: .numEntitiesRedacted)
        self.metadata = try container.decode([String: String].self, forKey: .metadata)
        // Results written before 5.0 carry no receipt; rebuild an unsigned one.
        self.receipt =
            try container.decodeIfPresent(OpenMedPolicyReceipt.self, forKey: .receipt)
            ?? Self.receipt(
                originalText: originalText,
                deidentifiedText: deidentifiedText,
                records: piiEntities,
                method: method,
                options: .unsigned
            )
    }
}
