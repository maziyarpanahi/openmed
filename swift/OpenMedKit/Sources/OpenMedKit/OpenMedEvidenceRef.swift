import CryptoKit
import Foundation

/// A value-free reference to one piece of evidence (platform contract item E1).
///
/// The Swift form of Python's `openmed.core.schemas.EvidenceRef` and of
/// `evidence_ref.schema.json`. A reference holds a controlled evidence type, a
/// `sha256:` or keyed `hmac-sha256:` digest of the referenced content and,
/// optionally, a media type, the schema identifier of the referenced document,
/// an opaque locator id and, for `textSpan` references, the half-open
/// `[start, end)` range of Unicode scalar offsets it covers. It never holds the
/// evidence itself, a path, a URL or a raw value.
///
/// Span evidence in OpenMedKit is a list of references: de-identification
/// results carry one `textSpan` locator per span, and
/// ``OpenMedContractSpan/evidence`` is `[OpenMedEvidenceRef]`.
/// ``canonicalJSON`` writes the RFC 8785 bytes Python's `to_json()` writes, and
/// ``init(jsonData:)`` accepts and refuses exactly what Python's `from_json()`
/// does, with the same reason codes. Errors never echo an input value.
public struct OpenMedEvidenceRef: Codable, Hashable, Sendable {
    /// What a reference points at.
    public enum Kind: String, Codable, CaseIterable, Sendable {
        /// The whole artifact whose canonical bytes hash to ``digest``.
        case digest
        /// A `[start, end)` range of Unicode scalar offsets inside a text
        /// artifact; ``digest`` is the digest of the covered text.
        case textSpan = "text_span"
    }

    /// The `[start, end)` Unicode scalar range of a `textSpan` reference.
    public struct TextLocation: Codable, Hashable, Sendable {
        /// Inclusive start offset.
        public let start: Int
        /// Exclusive end offset, greater than ``start``.
        public let end: Int

        /// Creates a location; ``OpenMedEvidenceRef`` validates the range.
        public init(start: Int, end: Int) {
            self.start = start
            self.end = end
        }
    }

    /// The record schema version this type reads and writes.
    public static let currentSchemaVersion = 1
    /// The default evidence type of a text locator.
    public static let textEvidenceType = "text"
    /// The largest offset JSON numbers carry exactly (`2^53 - 1`).
    public static let maximumOffset = 9_007_199_254_740_991

    /// `digest` or `textSpan`.
    public let kind: Kind
    /// Controlled token naming the evidence, for example `text`.
    public let evidenceType: String
    /// `sha256:<hex>` or keyed `hmac-sha256:<hex>` digest of the content.
    public let digest: String
    /// Optional IANA media type of the referenced bytes.
    public let mediaType: String?
    /// Optional controlled schema identifier of the referenced document.
    public let evidenceSchema: String?
    /// Optional opaque id of the artifact in a local store; never a path or URL.
    public let locator: String?
    /// The covered range for `textSpan`; `nil` for `digest`.
    public let location: TextLocation?

    /// The record schema version, always ``currentSchemaVersion``.
    public var schemaVersion: Int { Self.currentSchemaVersion }

    /// Creates and validates a reference.
    ///
    /// - Throws: ``OpenMedEvidenceRefError`` naming the first invalid member.
    public init(
        kind: Kind,
        evidenceType: String,
        digest: String,
        mediaType: String? = nil,
        evidenceSchema: String? = nil,
        locator: String? = nil,
        location: TextLocation? = nil
    ) throws {
        try self.init(
            kind: kind,
            evidenceType: evidenceType,
            digest: digest,
            mediaType: mediaType,
            evidenceSchema: evidenceSchema,
            locator: locator,
            location: location,
            locationMalformed: false
        )
    }

    /// Validates members in the order Python's `__post_init__` does.
    private init(
        kind: Kind,
        evidenceType: String,
        digest: String,
        mediaType: String?,
        evidenceSchema: String?,
        locator: String?,
        location: TextLocation?,
        locationMalformed: Bool
    ) throws {
        try Self.require(.token, evidenceType, .evidenceType, .tokenInvalid)
        try Self.require(.digest, digest, .digest, .digestInvalid)
        if let mediaType { try Self.require(.mediaType, mediaType, .mediaType, .mediaInvalid) }
        if let evidenceSchema { try Self.require(.schemaID, evidenceSchema, .evidenceSchema, .schemaInvalid) }
        if let locator { try Self.require(.locator, locator, .locator, .locatorInvalid) }
        switch kind {
        case .digest:
            guard location == nil, !locationMalformed else {
                throw OpenMedEvidenceRefError(.locationNotAllowed, field: .location)
            }
        case .textSpan:
            guard !locationMalformed, let location, location.start >= 0, location.start < location.end,
                location.end <= Self.maximumOffset
            else { throw OpenMedEvidenceRefError(.locationInvalid, field: .location) }
        }
        self.kind = kind
        self.evidenceType = evidenceType
        self.digest = digest
        self.mediaType = mediaType
        self.evidenceSchema = evidenceSchema
        self.locator = locator
        self.location = location
    }

    /// References a whole artifact by an existing digest.
    public static func digest(
        _ digest: String,
        evidenceType: String,
        mediaType: String? = nil,
        evidenceSchema: String? = nil,
        locator: String? = nil
    ) throws -> OpenMedEvidenceRef {
        try OpenMedEvidenceRef(
            kind: .digest,
            evidenceType: evidenceType,
            digest: digest,
            mediaType: mediaType,
            evidenceSchema: evidenceSchema,
            locator: locator
        )
    }

    /// References a `[start, end)` range of Unicode scalar offsets.
    ///
    /// - Parameters:
    ///   - digest: Digest of the covered content, typically a keyed
    ///     `hmac-sha256:` text hash.
    ///   - start: Inclusive start offset.
    ///   - end: Exclusive end offset, greater than `start`.
    ///   - evidenceType: Controlled token, `text` by default.
    ///   - locator: Optional opaque id of the source text artifact.
    public static func textSpan(
        digest: String,
        start: Int,
        end: Int,
        evidenceType: String = textEvidenceType,
        locator: String? = nil
    ) throws -> OpenMedEvidenceRef {
        try OpenMedEvidenceRef(
            kind: .textSpan,
            evidenceType: evidenceType,
            digest: digest,
            locator: locator,
            location: TextLocation(start: start, end: end)
        )
    }

    /// A text locator whose digest is the keyed text hash of `surface`.
    ///
    /// The covered text is hashed with ``hmacTextHash(_:key:)`` and dropped;
    /// it is never stored.
    ///
    /// - Parameters:
    ///   - surface: The text the range covers.
    ///   - start: Inclusive Unicode scalar start offset in the source text.
    ///   - end: Exclusive Unicode scalar end offset in the source text.
    ///   - key: HMAC key. The caller keeps custody of it.
    ///   - evidenceType: Controlled token, `text` by default.
    ///   - locator: Optional opaque id of the source text artifact.
    public static func textSpan(
        covering surface: String,
        start: Int,
        end: Int,
        key: SymmetricKey,
        evidenceType: String = textEvidenceType,
        locator: String? = nil
    ) throws -> OpenMedEvidenceRef {
        try textSpan(
            digest: hmacTextHash(surface, key: key),
            start: start,
            end: end,
            evidenceType: evidenceType,
            locator: locator
        )
    }

    /// `hmac-sha256:` of `surface` encoded as UTF-8, the form of Python's
    /// `hmac_text_hash()` and of a span's `text_hash`.
    public static func hmacTextHash(_ surface: String, key: SymmetricKey) -> String {
        let mac = HMAC<SHA256>.authenticationCode(for: Data(surface.utf8), using: key)
        return "hmac-sha256:" + mac.map { String(format: "%02x", $0) }.joined()
    }

    /// Parses one reference from strict JSON.
    ///
    /// Duplicate members, floats, non-finite numbers, unknown members, missing
    /// members and explicit `null` optional members are refused, as Python's
    /// `EvidenceRef.from_json()` refuses them.
    ///
    /// - Throws: ``OpenMedEvidenceRefError`` with Python's reason code.
    public init(jsonData: Data) throws {
        guard let parsed = ReceiptJSON.parse(jsonData), !parsed.containsFloat,
            case .object(let members) = parsed
        else { throw OpenMedEvidenceRefError(.recordInvalid) }
        var object: [String: OpenMedContractJSONValue] = [:]
        for member in members {
            object[member.key] = member.value.contractValue
        }
        try self.init(object: object)
    }

    /// The RFC 8785 canonical JSON bytes, identical to Python's `to_json()`.
    public var canonicalJSON: Data {
        ReceiptJSON.encode(receiptJSON)
    }

    /// `sha256:` digest of ``canonicalJSON``, Python's `ref_digest`.
    public var refDigest: String {
        "sha256:" + SHA256.hash(data: canonicalJSON).map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Codable

    private enum CodingKeys: String, CodingKey, CaseIterable {
        case digest
        case evidenceType = "evidence_type"
        case kind
        case schemaVersion = "schema_version"
        case evidenceSchema = "evidence_schema"
        case location
        case locator
        case mediaType = "media_type"
    }

    /// Decodes and validates a reference; a refusal is a value-free
    /// `DecodingError.dataCorrupted` whose description carries the reason code.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let object: [String: OpenMedContractJSONValue]
        do {
            object = try container.decode([String: OpenMedContractJSONValue].self)
        } catch {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "OpenMedEvidenceRef: record_invalid")
        }
        do {
            try self.init(object: object)
        } catch let error as OpenMedEvidenceRefError {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "OpenMedEvidenceRef: \(error)")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(digest, forKey: .digest)
        try container.encode(evidenceType, forKey: .evidenceType)
        try container.encode(kind, forKey: .kind)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encodeIfPresent(evidenceSchema, forKey: .evidenceSchema)
        try container.encodeIfPresent(location, forKey: .location)
        try container.encodeIfPresent(locator, forKey: .locator)
        try container.encodeIfPresent(mediaType, forKey: .mediaType)
    }

    // MARK: - Validation

    /// Validates a parsed object in the order Python's `from_dict()` does.
    init(object: [String: OpenMedContractJSONValue]) throws {
        let known = Set(CodingKeys.allCases.map(\.rawValue))
        guard object.keys.allSatisfy(known.contains) else { throw OpenMedEvidenceRefError(.fieldUnknown) }
        for field in [OpenMedEvidenceRefError.Field.digest, .evidenceType, .kind, .schemaVersion]
        where object[field.rawValue] == nil {
            throw OpenMedEvidenceRefError(.fieldMissing, field: field)
        }
        for field in [OpenMedEvidenceRefError.Field.evidenceSchema, .location, .locator, .mediaType]
        where object[field.rawValue] == .null {
            throw OpenMedEvidenceRefError(.fieldNull, field: field)
        }
        var location: TextLocation?
        var locationMalformed = false
        switch object["location"] {
        case nil:
            location = nil
        case .object(let members)?:
            // Member checks run last, as Python's location normalization does.
            if Set(members.keys) == ["start", "end"], case .integer(let start)? = members["start"],
                case .integer(let end)? = members["end"]
            {
                location = TextLocation(start: start, end: end)
            } else {
                locationMalformed = true
            }
        default:
            throw OpenMedEvidenceRefError(.locationInvalid, field: .location)
        }
        guard case .integer(Self.currentSchemaVersion)? = object["schema_version"] else {
            throw OpenMedEvidenceRefError(.schemaVersionUnsupported, field: .schemaVersion)
        }
        guard case .string(let rawKind)? = object["kind"], let kind = Kind(rawValue: rawKind) else {
            throw OpenMedEvidenceRefError(.kindUnsupported, field: .kind)
        }
        try self.init(
            kind: kind,
            evidenceType: Self.string(object["evidence_type"]),
            digest: Self.string(object["digest"]),
            mediaType: object["media_type"].map(Self.string),
            evidenceSchema: object["evidence_schema"].map(Self.string),
            locator: object["locator"].map(Self.string),
            location: location,
            locationMalformed: locationMalformed
        )
    }

    /// The string, or a non-ASCII stand-in that fails every grammar, so a
    /// mistyped member is refused at its own validation step.
    private static func string(_ value: OpenMedContractJSONValue?) -> String {
        if case .string(let text)? = value { return text }
        return "\u{FFFD}"
    }

    private static func require(
        _ grammar: OpenMedContractGrammar,
        _ value: String,
        _ field: OpenMedEvidenceRefError.Field,
        _ reason: OpenMedEvidenceRefError.Reason
    ) throws {
        guard grammar.matches(value) else { throw OpenMedEvidenceRefError(reason, field: field) }
    }

    var receiptJSON: ReceiptJSON {
        var members = [
            ReceiptJSON.Member(key: "digest", value: .string(digest)),
            ReceiptJSON.Member(key: "evidence_type", value: .string(evidenceType)),
            ReceiptJSON.Member(key: "kind", value: .string(kind.rawValue)),
            ReceiptJSON.Member(key: "schema_version", value: .integer(String(schemaVersion))),
        ]
        if let evidenceSchema { members.append(.init(key: "evidence_schema", value: .string(evidenceSchema))) }
        if let location {
            members.append(
                .init(
                    key: "location",
                    value: .object([
                        .init(key: "end", value: .integer(String(location.end))),
                        .init(key: "start", value: .integer(String(location.start))),
                    ])
                ))
        }
        if let locator { members.append(.init(key: "locator", value: .string(locator))) }
        if let mediaType { members.append(.init(key: "media_type", value: .string(mediaType))) }
        return .object(members)
    }
}

extension OpenMedEvidenceRef: CustomStringConvertible {
    /// Kind, evidence type and range only; never the digest's source.
    public var description: String {
        let range = location.map { " [\($0.start), \($0.end))" } ?? ""
        return "OpenMedEvidenceRef(\(kind.rawValue), \(evidenceType)\(range))"
    }
}

/// Why a decoded record's evidence differs from its wire form.
public enum OpenMedEvidenceDecodingNote: String, Codable, CaseIterable, Sendable {
    /// The payload carried the 4.x free-form evidence mapping. It decoded as an
    /// empty list; convert stored records with `openmed migrate`.
    case legacyMapping = "legacy_mapping"
}

/// A value-free refusal of an ``OpenMedEvidenceRef``.
///
/// The reason and field are the codes Python's `EvidenceRefError` reports.
public struct OpenMedEvidenceRefError: Error, Equatable, Sendable, CustomStringConvertible, LocalizedError {
    /// Stable reason codes, shared with Python and the Android kit.
    public enum Reason: String, CaseIterable, Sendable {
        case recordInvalid = "record_invalid"
        case fieldUnknown = "field_unknown"
        case fieldMissing = "field_missing"
        case fieldNull = "field_null"
        case schemaVersionUnsupported = "schema_version_unsupported"
        case kindUnsupported = "kind_unsupported"
        case tokenInvalid = "token_invalid"
        case digestInvalid = "digest_invalid"
        case mediaInvalid = "media_invalid"
        case schemaInvalid = "schema_invalid"
        case locatorInvalid = "locator_invalid"
        case locationInvalid = "location_invalid"
        case locationNotAllowed = "location_not_allowed"
    }

    /// The known member a refusal names.
    public enum Field: String, CaseIterable, Sendable {
        case schemaVersion = "schema_version"
        case kind
        case evidenceType = "evidence_type"
        case digest
        case mediaType = "media_type"
        case evidenceSchema = "evidence_schema"
        case locator
        case location
    }

    /// Why the reference was refused.
    public let reason: Reason
    /// The offending member, when the refusal names one.
    public let field: Field?

    /// Creates a refusal.
    public init(_ reason: Reason, field: Field? = nil) {
        self.reason = reason
        self.field = field
    }

    /// `<field>: <reason>` or `<reason>`, as Python formats it.
    public var description: String {
        field.map { "\($0.rawValue): \(reason.rawValue)" } ?? reason.rawValue
    }

    public var errorDescription: String? { description }
}

extension OpenMedEvidenceRef {
    /// Decodes a contract record's `evidence` member: a list of references, or
    /// a 4.x free-form mapping read as an empty list with a decoding note.
    static func decodeContractEvidence<Key: CodingKey>(
        from container: KeyedDecodingContainer<Key>,
        forKey key: Key
    ) throws -> (refs: [OpenMedEvidenceRef], note: OpenMedEvidenceDecodingNote?) {
        if (try? container.decode([String: OpenMedContractJSONValue].self, forKey: key)) != nil {
            return ([], .legacyMapping)
        }
        return (try container.decode([OpenMedEvidenceRef].self, forKey: key), nil)
    }

    /// The per-process key OpenMedKit uses for text locators when the caller
    /// supplies none, like Python's per-pipeline key: digests stay stable
    /// within one process and cannot be linked across processes.
    static let processTextKey = SymmetricKey(size: .bits256)

    /// A text locator for the `[start, end)` scalar range of `source`, keyed
    /// with ``processTextKey``; `nil` when the range is empty or out of bounds.
    static func processTextLocator(in source: String, start: Int, end: Int) -> OpenMedEvidenceRef? {
        guard start >= 0, start < end, PostProcessing.scalarRange(in: source, start: start, end: end) != nil else {
            return nil
        }
        return try? textSpan(
            covering: PostProcessing.scalarSubstring(source, start: start, end: end),
            start: start,
            end: end,
            key: processTextKey
        )
    }
}

/// The ASCII grammars of the shared contract records, checked by whole match.
enum OpenMedContractGrammar: CaseIterable {
    case token
    case digest
    case schemaID
    case mediaType
    case locator
    /// A dotted receipt type such as `deidentification`.
    case receiptType
    /// A receipt map key such as `entities.FIRST_NAME`.
    case receiptKey
    case countBand
    case label
    case version
    case timestamp
    case keyID
    case signatureValue
    case revision
    /// A hub-style model id (`org/name`), before it becomes a receipt label.
    case hubModelID

    private var pattern: String {
        switch self {
        case .token: return "[a-z][a-z0-9_]{0,63}"
        case .digest: return "(?:sha256|hmac-sha256):[0-9a-f]{64}"
        case .schemaID: return "[a-z][a-z0-9_.-]{0,127}"
        case .mediaType: return "(?=.{3,127}\\z)[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*"
        case .locator: return "[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}"
        case .receiptType: return "(?=.{1,128}\\z)[a-z][a-z0-9_]*(?:\\.[a-z0-9_]+)*"
        case .receiptKey: return "[a-z][a-z0-9_]{0,63}(?:\\.[A-Za-z0-9_]{1,64}){0,3}"
        case .countBand: return "[a-z0-9][a-z0-9_.+-]{0,63}"
        case .label: return "[a-z0-9][a-z0-9_.:+-]{0,127}"
        case .version: return "[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"
        case .timestamp: return "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
        case .keyID: return "[A-Za-z0-9][A-Za-z0-9._:-]{0,127}"
        case .signatureValue: return "[0-9a-f]{64}"
        case .revision: return "[0-9a-f]{7,64}"
        case .hubModelID: return "[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?"
        }
    }

    // NSRegularExpression is immutable and documented as thread-safe.
    private static let expressions: [String: NSRegularExpression] = {
        var table: [String: NSRegularExpression] = [:]
        for grammar in OpenMedContractGrammar.allCases {
            table[grammar.pattern] = try? NSRegularExpression(pattern: "\\A(?:" + grammar.pattern + ")\\z")
        }
        return table
    }()

    /// Whether every scalar of `value` is ASCII and the grammar matches all of it.
    func matches(_ value: String) -> Bool {
        guard value.unicodeScalars.allSatisfy(\.isASCII), let expression = Self.expressions[pattern] else {
            return false
        }
        let range = NSRange(value.startIndex..<value.endIndex, in: value)
        return expression.firstMatch(in: value, range: range) != nil
    }
}

extension ReceiptJSON {
    /// Whether a float literal appears anywhere; strict contract records refuse it.
    var containsFloat: Bool {
        switch self {
        case .double: return true
        case .object(let members): return members.contains { $0.value.containsFloat }
        case .array(let values): return values.contains { $0.containsFloat }
        default: return false
        }
    }

    /// The value as a contract JSON value; integers beyond `Int` become numbers.
    var contractValue: OpenMedContractJSONValue {
        switch self {
        case .object(let members):
            var object: [String: OpenMedContractJSONValue] = [:]
            for member in members { object[member.key] = member.value.contractValue }
            return .object(object)
        case .array(let values): return .array(values.map(\.contractValue))
        case .string(let value): return .string(value)
        case .integer(let digits): return Int(digits).map(OpenMedContractJSONValue.integer) ?? .number(Double(digits) ?? 0)
        case .double(let value): return .number(value)
        case .boolean(let value): return .bool(value)
        case .null: return .null
        }
    }
}
