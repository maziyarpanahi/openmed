import CryptoKit
import Foundation

/// A value-free receipt for one policy-governed operation (platform contract item P1).
///
/// The Swift form of Python's `openmed.core.schemas.PolicyReceipt` and of
/// `policy_receipt.schema.json`. A receipt records that an operation happened
/// and what it decided with controlled codes, counts, count bands, digests,
/// labels, flags and ``OpenMedEvidenceRef`` values only. It never holds source
/// text, replacements, identifiers, paths or credentials.
///
/// Every OpenMedKit de-identification result carries one
/// (``DeidentificationResult/receipt``, ``PolicyDeidentificationResult/receipt``).
/// ``canonicalJSON`` writes the RFC 8785 bytes Python's `to_json()` writes,
/// ``init(jsonData:)`` accepts and refuses exactly what Python's `from_json()`
/// does with the same reason codes, and a receipt signed with a caller-supplied
/// key verifies with ``OpenMedReceiptVerifier/verifyPolicyReceipt(_:keyID:)``
/// and with Python's `verify_policy_receipt`.
public struct OpenMedPolicyReceipt: Hashable, Sendable {
    /// The envelope schema version this type reads and writes.
    public static let currentSchemaVersion = 1
    /// The only signature algorithm.
    public static let signatureAlgorithm = "HMAC-SHA256"
    /// The most entries a map or the evidence list may hold.
    public static let maximumEntries = 256
    /// The most distinct reason codes a receipt may hold.
    public static let maximumReasonCodes = 64
    /// The largest count JSON numbers carry exactly (`2^53 - 1`).
    public static let maximumCount = 9_007_199_254_740_991

    /// Dotted controlled name of what the receipt attests, such as `deidentification`.
    public let receiptType: String
    /// Controlled outcome token, such as `completed`.
    public let decision: String
    /// Schema identifier of the record the receipt describes.
    public let sourceSchema: String?
    /// The policy the operation ran under.
    public let policy: OpenMedReceiptPolicy?
    /// Controlled reason codes, sorted and unique.
    public let reasonCodes: [String]
    /// Non-negative counts keyed by controlled names.
    public let counts: [String: Int]
    /// Coarse count bands keyed by controlled names.
    public let countBands: [String: String]
    /// `sha256:` or keyed `hmac-sha256:` digests keyed by controlled names.
    public let digests: [String: String]
    /// Lowercase controlled labels keyed by controlled names.
    public let labels: [String: String]
    /// Booleans keyed by controlled names.
    public let flags: [String: Bool]
    /// Value-free evidence references, in canonical order.
    public let evidence: [OpenMedEvidenceRef]
    /// Caller-supplied UTC time (`YYYY-MM-DDTHH:MM:SSZ`); OpenMedKit never reads a clock for it.
    public let issuedAt: String?
    /// HMAC-SHA256 signature over the unsigned canonical bytes.
    public let signature: OpenMedReceiptSignature?

    /// The envelope schema version, always ``currentSchemaVersion``.
    public var schemaVersion: Int { Self.currentSchemaVersion }

    /// Whether a signature is attached (not whether it verifies).
    public var isSigned: Bool { signature != nil }

    /// Creates an unsigned receipt, validated as Python's constructor does.
    ///
    /// Reason codes are stored sorted and unique, and evidence in canonical
    /// order without duplicates.
    ///
    /// - Throws: ``OpenMedPolicyReceiptError`` naming the field and reason,
    ///   never the value.
    public init(
        receiptType: String,
        decision: String,
        sourceSchema: String? = nil,
        policy: OpenMedReceiptPolicy? = nil,
        reasonCodes: [String] = [],
        counts: [String: Int] = [:],
        countBands: [String: String] = [:],
        digests: [String: String] = [:],
        labels: [String: String] = [:],
        flags: [String: Bool] = [:],
        evidence: [OpenMedEvidenceRef] = [],
        issuedAt: String? = nil
    ) throws {
        try Self.require(.receiptType, receiptType, .receiptType, .tokenInvalid)
        try Self.require(.token, decision, .decision, .tokenInvalid)
        if let sourceSchema { try Self.require(.schemaID, sourceSchema, .sourceSchema, .schemaInvalid) }
        let codes = try Self.reasonCodes(reasonCodes)
        try Self.keys(counts.keys, .counts)
        guard counts.values.allSatisfy({ (0...Self.maximumCount).contains($0) }) else {
            throw OpenMedPolicyReceiptError(.countInvalid, field: .counts)
        }
        try Self.stringMap(countBands, .countBands, .countBand, .bandInvalid)
        try Self.stringMap(digests, .digests, .digest, .digestInvalid)
        try Self.stringMap(labels, .labels, .label, .labelInvalid)
        try Self.keys(flags.keys, .flags)
        let refs = try Self.canonicalEvidence(evidence)
        if let issuedAt { try Self.require(.timestamp, issuedAt, .issuedAt, .timestampInvalid) }
        self.init(
            unchecked: receiptType,
            decision: decision,
            sourceSchema: sourceSchema,
            policy: policy,
            reasonCodes: codes,
            counts: counts,
            countBands: countBands,
            digests: digests,
            labels: labels,
            flags: flags,
            evidence: refs,
            issuedAt: issuedAt,
            signature: nil
        )
    }

    /// Stores members that are already valid and canonical.
    init(
        unchecked receiptType: String,
        decision: String,
        sourceSchema: String?,
        policy: OpenMedReceiptPolicy?,
        reasonCodes: [String],
        counts: [String: Int],
        countBands: [String: String],
        digests: [String: String],
        labels: [String: String],
        flags: [String: Bool],
        evidence: [OpenMedEvidenceRef],
        issuedAt: String?,
        signature: OpenMedReceiptSignature?
    ) {
        self.receiptType = receiptType
        self.decision = decision
        self.sourceSchema = sourceSchema
        self.policy = policy
        self.reasonCodes = reasonCodes
        self.counts = counts
        self.countBands = countBands
        self.digests = digests
        self.labels = labels
        self.flags = flags
        self.evidence = evidence
        self.issuedAt = issuedAt
        self.signature = signature
    }

    // MARK: - Wire form

    /// The RFC 8785 canonical JSON bytes, including `signature`; identical to
    /// Python's `to_json()`.
    public var canonicalJSON: Data { ReceiptJSON.encode(receiptJSON(signed: true)) }

    /// The canonical bytes without `signature`: the signed payload.
    public var unsignedCanonicalJSON: Data { ReceiptJSON.encode(receiptJSON(signed: false)) }

    /// `sha256:` digest of ``unsignedCanonicalJSON``, Python's `receipt_digest`.
    ///
    /// It identifies the content whether or not, and with which key, the
    /// receipt was signed.
    public var receiptDigest: String { Self.sha256(unsignedCanonicalJSON) }

    /// A copy signed with a caller-supplied HMAC-SHA256 key.
    ///
    /// - Parameters:
    ///   - key: Non-empty key; OpenMedKit never supplies one.
    ///   - keyID: Non-secret identifier recorded next to the signature.
    /// - Throws: ``OpenMedPolicyReceiptError`` `signing_key_missing` for an
    ///   empty key, `key_id_invalid` for a malformed key id.
    public func signed(with key: SymmetricKey, keyID: String) throws -> OpenMedPolicyReceipt {
        guard key.bitCount > 0 else { throw OpenMedPolicyReceiptError(.signingKeyMissing) }
        try Self.require(.keyID, keyID, .signatureKeyID, .keyIDInvalid)
        return signedUnchecked(with: key, keyID: keyID)
    }

    func signedUnchecked(with key: SymmetricKey, keyID: String) -> OpenMedPolicyReceipt {
        let mac = HMAC<SHA256>.authenticationCode(for: unsignedCanonicalJSON, using: key)
        return replacingSignature(
            OpenMedReceiptSignature(unchecked: keyID, value: mac.map { String(format: "%02x", $0) }.joined()))
    }

    /// A copy without a signature.
    public func unsigned() -> OpenMedPolicyReceipt { replacingSignature(nil) }

    /// Verifies the signature offline with `key`; see
    /// ``OpenMedReceiptVerifier/verifyPolicyReceipt(_:keyID:)``.
    public func verify(key: SymmetricKey, keyID: String? = nil) -> OpenMedPolicyReceiptVerification {
        guard let verifier = OpenMedReceiptVerifier(key: key) else {
            return OpenMedPolicyReceiptVerification(reason: .receiptInvalid)
        }
        return verifier.verifyPolicyReceipt(canonicalJSON, keyID: keyID)
    }

    private func replacingSignature(_ signature: OpenMedReceiptSignature?) -> OpenMedPolicyReceipt {
        OpenMedPolicyReceipt(
            unchecked: receiptType,
            decision: decision,
            sourceSchema: sourceSchema,
            policy: policy,
            reasonCodes: reasonCodes,
            counts: counts,
            countBands: countBands,
            digests: digests,
            labels: labels,
            flags: flags,
            evidence: evidence,
            issuedAt: issuedAt,
            signature: signature
        )
    }

    func receiptJSON(signed: Bool) -> ReceiptJSON {
        func map<Value>(_ values: [String: Value], _ encode: (Value) -> ReceiptJSON) -> ReceiptJSON {
            .object(values.map { ReceiptJSON.Member(key: $0.key, value: encode($0.value)) })
        }
        var members: [ReceiptJSON.Member] = [
            .init(key: "count_bands", value: map(countBands) { .string($0) }),
            .init(key: "counts", value: map(counts) { .integer(String($0)) }),
            .init(key: "decision", value: .string(decision)),
            .init(key: "digests", value: map(digests) { .string($0) }),
            .init(key: "evidence", value: .array(evidence.map(\.receiptJSON))),
            .init(key: "flags", value: map(flags) { .boolean($0) }),
            .init(key: "issued_at", value: issuedAt.map(ReceiptJSON.string) ?? .null),
            .init(key: "labels", value: map(labels) { .string($0) }),
            .init(key: "policy", value: policy?.receiptJSON ?? .null),
            .init(key: "reason_codes", value: .array(reasonCodes.map(ReceiptJSON.string))),
            .init(key: "receipt_type", value: .string(receiptType)),
            .init(key: "schema_version", value: .integer(String(schemaVersion))),
            .init(key: "source_schema", value: sourceSchema.map(ReceiptJSON.string) ?? .null),
        ]
        if signed { members.append(.init(key: "signature", value: signature?.receiptJSON ?? .null)) }
        return .object(members)
    }

    // MARK: - Parsing

    /// Parses strict receipt JSON exactly as Python's `PolicyReceipt.from_json()`.
    ///
    /// Duplicate members, float literals, unknown or missing members, members
    /// that fail their grammar and a wire form that is not already canonical
    /// (unsorted reason codes or evidence) are refused.
    ///
    /// - Throws: ``OpenMedPolicyReceiptError`` with Python's reason code and
    ///   field; never the value.
    public init(jsonData: Data) throws {
        guard let parsed = ReceiptJSON.parse(jsonData), !parsed.containsFloat else {
            throw OpenMedPolicyReceiptError(.recordInvalid)
        }
        try self.init(parsed: parsed)
    }

    init(parsed: ReceiptJSON) throws {
        typealias Failure = OpenMedPolicyReceiptError
        guard case .object(let members) = parsed else { throw Failure(.recordInvalid) }
        let object = try Self.exactMembers(members, Self.fieldNames, context: nil)
        guard case .array(let rawEvidence) = object["evidence"]! else { throw Failure(.evidenceInvalid, field: .evidence) }
        guard case .array(let rawCodes) = object["reason_codes"]! else {
            throw Failure(.reasonCodesInvalid, field: .reasonCodes)
        }
        let refs: [OpenMedEvidenceRef]
        do {
            refs = try rawEvidence.map { item in
                guard case .object(let fields) = item.contractValue else { throw Failure(.evidenceInvalid, field: .evidence) }
                return try OpenMedEvidenceRef(object: fields)
            }
        } catch {
            throw Failure(.evidenceInvalid, field: .evidence)
        }
        let policy = try OpenMedReceiptPolicy(parsed: object["policy"]!)
        var maps: [OpenMedPolicyReceiptError.Field: [ReceiptJSON.Member]] = [:]
        for field in [OpenMedPolicyReceiptError.Field.counts, .countBands, .digests, .labels, .flags] {
            guard case .object(let entries) = object[field.rawValue]! else { throw Failure(.mappingInvalid, field: field) }
            maps[field] = entries
        }
        let signature = try OpenMedReceiptSignature(parsed: object["signature"]!)
        guard case .integer(let version) = object["schema_version"]!, version == String(Self.currentSchemaVersion) else {
            throw Failure(.schemaVersionUnsupported, field: .schemaVersion)
        }
        let receiptType = Self.string(object["receipt_type"]!)
        try Self.require(.receiptType, receiptType, .receiptType, .tokenInvalid)
        let decision = Self.string(object["decision"]!)
        try Self.require(.token, decision, .decision, .tokenInvalid)
        let sourceSchema = try Self.optionalString(object["source_schema"]!, .schemaID, .sourceSchema, .schemaInvalid)
        let codes = try Self.reasonCodes(rawCodes.map(Self.string))
        let counts = try Self.parsedMap(maps[.counts]!, .counts) { value -> Int? in
            guard case .integer(let digits) = value, let count = Int(digits), (0...Self.maximumCount).contains(count)
            else { return nil }
            return count
        }
        let countBands = try Self.parsedStrings(maps[.countBands]!, .countBands, .countBand, .bandInvalid)
        let digests = try Self.parsedStrings(maps[.digests]!, .digests, .digest, .digestInvalid)
        let labels = try Self.parsedStrings(maps[.labels]!, .labels, .label, .labelInvalid)
        let flags = try Self.parsedMap(maps[.flags]!, .flags) { value -> Bool? in
            guard case .boolean(let flag) = value else { return nil }
            return flag
        }
        let canonicalRefs = try Self.canonicalEvidence(refs)
        let issuedAt = try Self.optionalString(object["issued_at"]!, .timestamp, .issuedAt, .timestampInvalid)
        guard Self.sameStrings(rawCodes.map(Self.string), codes),
            refs.map(\.canonicalJSON) == canonicalRefs.map(\.canonicalJSON)
        else {
            // Signed bytes must equal re-serialized bytes, so the wire form
            // must already be canonical: sorted, unique codes and references.
            throw Failure(.recordNotCanonical)
        }
        self.init(
            unchecked: receiptType,
            decision: decision,
            sourceSchema: sourceSchema,
            policy: policy,
            reasonCodes: codes,
            counts: counts,
            countBands: countBands,
            digests: digests,
            labels: labels,
            flags: flags,
            evidence: canonicalRefs,
            issuedAt: issuedAt,
            signature: signature
        )
    }

    static let fieldNames = [
        "count_bands", "counts", "decision", "digests", "evidence", "flags", "issued_at", "labels", "policy",
        "reason_codes", "receipt_type", "schema_version", "signature", "source_schema",
    ]

    // MARK: - Validation helpers

    /// The members of an object that has exactly `names`, by name.
    ///
    /// Python's `_exact_fields`: an unknown member fails first (naming only the
    /// enclosing object), then the first missing member in sorted order.
    static func exactMembers(
        _ members: [ReceiptJSON.Member],
        _ names: [String],
        context: OpenMedPolicyReceiptError.Field?
    ) throws -> [String: ReceiptJSON] {
        var object: [String: ReceiptJSON] = [:]
        for member in members {
            guard let name = names.first(where: { ReceiptJSON.sameKey($0, member.key) }) else {
                throw OpenMedPolicyReceiptError(.fieldUnknown, field: context)
            }
            object[name] = member.value
        }
        for name in names.sorted() where object[name] == nil {
            let qualified = context.map { "\($0.rawValue).\(name)" } ?? name
            throw OpenMedPolicyReceiptError(.fieldMissing, field: OpenMedPolicyReceiptError.Field(rawValue: qualified))
        }
        return object
    }

    static func require(
        _ grammar: OpenMedContractGrammar,
        _ value: String,
        _ field: OpenMedPolicyReceiptError.Field,
        _ reason: OpenMedPolicyReceiptError.Reason
    ) throws {
        guard grammar.matches(value) else { throw OpenMedPolicyReceiptError(reason, field: field) }
    }

    /// The string, or a non-ASCII stand-in that fails every grammar.
    static func string(_ value: ReceiptJSON) -> String {
        if case .string(let text) = value { return text }
        return "\u{FFFD}"
    }

    static func optionalString(
        _ value: ReceiptJSON,
        _ grammar: OpenMedContractGrammar,
        _ field: OpenMedPolicyReceiptError.Field,
        _ reason: OpenMedPolicyReceiptError.Reason
    ) throws -> String? {
        if case .null = value { return nil }
        let text = string(value)
        try require(grammar, text, field, reason)
        return text
    }

    private static func reasonCodes(_ codes: [String]) throws -> [String] {
        guard codes.allSatisfy(OpenMedContractGrammar.token.matches) else {
            throw OpenMedPolicyReceiptError(.reasonCodeInvalid, field: .reasonCodes)
        }
        let unique = sortedByScalars(Array(Set(codes)))
        guard unique.count <= maximumReasonCodes else {
            throw OpenMedPolicyReceiptError(.tooManyEntries, field: .reasonCodes)
        }
        return unique
    }

    private static func keys<Keys: Collection>(_ keys: Keys, _ field: OpenMedPolicyReceiptError.Field) throws
    where Keys.Element == String {
        guard keys.count <= maximumEntries else { throw OpenMedPolicyReceiptError(.tooManyEntries, field: field) }
        guard keys.allSatisfy(OpenMedContractGrammar.receiptKey.matches) else {
            throw OpenMedPolicyReceiptError(.keyInvalid, field: field)
        }
    }

    private static func stringMap(
        _ values: [String: String],
        _ field: OpenMedPolicyReceiptError.Field,
        _ grammar: OpenMedContractGrammar,
        _ reason: OpenMedPolicyReceiptError.Reason
    ) throws {
        try keys(values.keys, field)
        guard values.values.allSatisfy(grammar.matches) else { throw OpenMedPolicyReceiptError(reason, field: field) }
    }

    private static func parsedMap<Value>(
        _ entries: [ReceiptJSON.Member],
        _ field: OpenMedPolicyReceiptError.Field,
        _ read: (ReceiptJSON) -> Value?
    ) throws -> [String: Value] {
        try keys(entries.map(\.key), field)
        var result: [String: Value] = [:]
        for entry in entries.sorted(by: { $0.key.unicodeScalars.lexicographicallyPrecedes($1.key.unicodeScalars) }) {
            guard let value = read(entry.value) else {
                throw OpenMedPolicyReceiptError(Self.valueReason(field), field: field)
            }
            result[entry.key] = value
        }
        return result
    }

    private static func parsedStrings(
        _ entries: [ReceiptJSON.Member],
        _ field: OpenMedPolicyReceiptError.Field,
        _ grammar: OpenMedContractGrammar,
        _ reason: OpenMedPolicyReceiptError.Reason
    ) throws -> [String: String] {
        try parsedMap(entries, field) { value in
            guard case .string(let text) = value, grammar.matches(text) else { return nil }
            return text
        }
    }

    private static func valueReason(_ field: OpenMedPolicyReceiptError.Field) -> OpenMedPolicyReceiptError.Reason {
        switch field {
        case .counts: return .countInvalid
        case .countBands: return .bandInvalid
        case .digests: return .digestInvalid
        case .labels: return .labelInvalid
        default: return .flagInvalid
        }
    }

    private static func canonicalEvidence(_ refs: [OpenMedEvidenceRef]) throws -> [OpenMedEvidenceRef] {
        var unique: [Data: OpenMedEvidenceRef] = [:]
        for ref in refs { unique[ref.canonicalJSON] = ref }
        guard unique.count <= maximumEntries else { throw OpenMedPolicyReceiptError(.tooManyEntries, field: .evidence) }
        return unique.values.sorted { lhs, rhs in
            // Python's `EvidenceRef.sort_key`: evidence type, kind, digest, JSON.
            let left = [lhs.evidenceType, lhs.kind.rawValue, lhs.digest, String(decoding: lhs.canonicalJSON, as: UTF8.self)]
            let right = [rhs.evidenceType, rhs.kind.rawValue, rhs.digest, String(decoding: rhs.canonicalJSON, as: UTF8.self)]
            for (a, b) in zip(left, right) where !ReceiptJSON.sameKey(a, b) {
                return a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars)
            }
            return false
        }
    }

    private static func sortedByScalars(_ values: [String]) -> [String] {
        values.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
    }

    private static func sameStrings(_ lhs: [String], _ rhs: [String]) -> Bool {
        lhs.count == rhs.count && zip(lhs, rhs).allSatisfy(ReceiptJSON.sameKey)
    }

    static func sha256(_ data: Data) -> String {
        "sha256:" + SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - Codable

extension OpenMedPolicyReceipt: Codable {
    /// Decodes and validates a receipt object; a refusal is a value-free
    /// `DecodingError.dataCorrupted` whose description carries the reason code.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let value: OpenMedContractJSONValue
        do {
            value = try container.decode(OpenMedContractJSONValue.self)
        } catch {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "OpenMedPolicyReceipt: record_invalid")
        }
        do {
            try self.init(parsed: value.receiptJSON)
        } catch let error as OpenMedPolicyReceiptError {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "OpenMedPolicyReceipt: \(error.description)")
        }
    }

    /// Encodes every member, with explicit `null` for absent ones.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(receiptJSON(signed: true).contractValue)
    }
}

extension OpenMedPolicyReceipt: CustomStringConvertible {
    /// Type, decision and signing state only.
    public var description: String {
        "OpenMedPolicyReceipt(\(receiptType), \(decision), \(isSigned ? "signed" : "unsigned"))"
    }
}

// MARK: - Policy and signature

/// The policy a receipt was produced under.
public struct OpenMedReceiptPolicy: Hashable, Sendable {
    /// Controlled policy identifier, such as `hipaa_safe_harbor`.
    public let policyID: String
    /// Policy version, such as `1`.
    public let version: String?
    /// Digest of the resolved policy document.
    public let digest: String?

    /// Creates a policy reference, validated as Python's `ReceiptPolicy`.
    ///
    /// - Throws: ``OpenMedPolicyReceiptError`` for a malformed member.
    public init(policyID: String, version: String? = nil, digest: String? = nil) throws {
        try OpenMedPolicyReceipt.require(.schemaID, policyID, .policyID, .tokenInvalid)
        if let version { try OpenMedPolicyReceipt.require(.version, version, .policyVersion, .versionInvalid) }
        if let digest { try OpenMedPolicyReceipt.require(.digest, digest, .policyDigest, .digestInvalid) }
        self.init(unchecked: policyID, version: version, digest: digest)
    }

    init(unchecked policyID: String, version: String?, digest: String?) {
        self.policyID = policyID
        self.version = version
        self.digest = digest
    }

    /// `nil` for JSON `null`, else a strictly parsed `policy` object.
    init?(parsed value: ReceiptJSON) throws {
        if case .null = value { return nil }
        guard case .object(let members) = value else {
            throw OpenMedPolicyReceiptError(.recordInvalid, field: .policy)
        }
        let object = try OpenMedPolicyReceipt.exactMembers(members, ["digest", "policy_id", "version"], context: .policy)
        let policyID = OpenMedPolicyReceipt.string(object["policy_id"]!)
        try OpenMedPolicyReceipt.require(.schemaID, policyID, .policyID, .tokenInvalid)
        let version = try OpenMedPolicyReceipt.optionalString(
            object["version"]!, .version, .policyVersion, .versionInvalid)
        let digest = try OpenMedPolicyReceipt.optionalString(object["digest"]!, .digest, .policyDigest, .digestInvalid)
        self.init(unchecked: policyID, version: version, digest: digest)
    }

    var receiptJSON: ReceiptJSON {
        .object([
            .init(key: "digest", value: digest.map(ReceiptJSON.string) ?? .null),
            .init(key: "policy_id", value: .string(policyID)),
            .init(key: "version", value: version.map(ReceiptJSON.string) ?? .null),
        ])
    }
}

/// HMAC-SHA256 signature over a receipt's unsigned canonical bytes.
public struct OpenMedReceiptSignature: Hashable, Sendable {
    /// Always `HMAC-SHA256`.
    public let algorithm: String
    /// Non-secret identifier of the signing key.
    public let keyID: String
    /// 64 lowercase hex digits.
    public let value: String

    init(unchecked keyID: String, value: String) {
        self.algorithm = OpenMedPolicyReceipt.signatureAlgorithm
        self.keyID = keyID
        self.value = value
    }

    /// `nil` for JSON `null`, else a strictly parsed `signature` object.
    init?(parsed value: ReceiptJSON) throws {
        if case .null = value { return nil }
        guard case .object(let members) = value else {
            throw OpenMedPolicyReceiptError(.recordInvalid, field: .signature)
        }
        let object = try OpenMedPolicyReceipt.exactMembers(members, ["algorithm", "key_id", "value"], context: .signature)
        let keyID = OpenMedPolicyReceipt.string(object["key_id"]!)
        try OpenMedPolicyReceipt.require(.keyID, keyID, .signatureKeyID, .keyIDInvalid)
        guard case .string(let algorithm) = object["algorithm"]!,
            ReceiptJSON.sameKey(algorithm, OpenMedPolicyReceipt.signatureAlgorithm)
        else { throw OpenMedPolicyReceiptError(.signatureAlgorithmUnsupported, field: .signature) }
        let mac = OpenMedPolicyReceipt.string(object["value"]!)
        try OpenMedPolicyReceipt.require(.signatureValue, mac, .signatureValue, .signatureInvalid)
        self.init(unchecked: keyID, value: mac)
    }

    var receiptJSON: ReceiptJSON {
        .object([
            .init(key: "algorithm", value: .string(algorithm)),
            .init(key: "key_id", value: .string(keyID)),
            .init(key: "value", value: .string(value)),
        ])
    }
}

// MARK: - Errors and verification

/// A value-free refusal of an ``OpenMedPolicyReceipt``.
///
/// The reason and field are the codes Python's `PolicyReceiptError` reports.
public struct OpenMedPolicyReceiptError: Error, Equatable, Sendable, CustomStringConvertible, LocalizedError {
    /// Stable reason codes, shared with Python and the Android kit.
    public enum Reason: String, CaseIterable, Sendable {
        case recordInvalid = "record_invalid"
        case fieldUnknown = "field_unknown"
        case fieldMissing = "field_missing"
        case mappingInvalid = "mapping_invalid"
        case tooManyEntries = "too_many_entries"
        case keyInvalid = "key_invalid"
        case countInvalid = "count_invalid"
        case bandInvalid = "band_invalid"
        case digestInvalid = "digest_invalid"
        case labelInvalid = "label_invalid"
        case flagInvalid = "flag_invalid"
        case reasonCodesInvalid = "reason_codes_invalid"
        case reasonCodeInvalid = "reason_code_invalid"
        case evidenceInvalid = "evidence_invalid"
        case timestampInvalid = "timestamp_invalid"
        case signatureInvalid = "signature_invalid"
        case keyIDInvalid = "key_id_invalid"
        case signatureAlgorithmUnsupported = "signature_algorithm_unsupported"
        case schemaVersionUnsupported = "schema_version_unsupported"
        case tokenInvalid = "token_invalid"
        case schemaInvalid = "schema_invalid"
        case versionInvalid = "version_invalid"
        case recordNotCanonical = "record_not_canonical"
        case signingKeyMissing = "signing_key_missing"
    }

    /// The known member a refusal names.
    public enum Field: String, CaseIterable, Sendable {
        case countBands = "count_bands"
        case counts
        case decision
        case digests
        case evidence
        case flags
        case issuedAt = "issued_at"
        case labels
        case policy
        case reasonCodes = "reason_codes"
        case receiptType = "receipt_type"
        case schemaVersion = "schema_version"
        case signature
        case sourceSchema = "source_schema"
        case policyDigest = "policy.digest"
        case policyID = "policy.policy_id"
        case policyVersion = "policy.version"
        case signatureAlgorithm = "signature.algorithm"
        case signatureKeyID = "signature.key_id"
        case signatureValue = "signature.value"
    }

    /// Why the receipt was refused.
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

/// The outcome of verifying a policy receipt's signature.
public struct OpenMedPolicyReceiptVerification: Equatable, Sendable, CustomStringConvertible {
    /// Python's verification reason codes.
    public enum Reason: String, CaseIterable, Sendable {
        case verified
        case receiptInvalid = "receipt_invalid"
        case receiptUnsigned = "receipt_unsigned"
        case signatureAlgorithmUnsupported = "signature_algorithm_unsupported"
        case signatureKeyMismatch = "signature_key_mismatch"
        case signatureMismatch = "signature_mismatch"
    }

    /// Why the receipt did or did not verify.
    public let reason: Reason
    /// The key id recorded on the receipt, when it parsed and was signed.
    public let keyID: String?
    /// The receipt's ``OpenMedPolicyReceipt/receiptDigest``, when it parsed.
    public let receiptDigest: String?

    /// Whether the signature verifies.
    public var isValid: Bool { reason == .verified }

    init(reason: Reason, keyID: String? = nil, receiptDigest: String? = nil) {
        self.reason = reason
        self.keyID = keyID
        self.receiptDigest = receiptDigest
    }

    /// The reason code only.
    public var description: String { "OpenMedPolicyReceiptVerification(\(reason.rawValue))" }
}

extension OpenMedReceiptVerifier {
    /// Verifies a policy receipt's HMAC-SHA256 signature offline, exactly as
    /// Python's `verify_policy_receipt`.
    ///
    /// The receipt is parsed strictly first, so a tampered member that breaks
    /// the schema fails with `receipt_invalid` and one that keeps it fails with
    /// `signature_mismatch`. The MAC is compared in constant time. This adds
    /// policy receipts next to ``verify(_:)``, which keeps verifying audit
    /// reports unchanged.
    ///
    /// - Parameters:
    ///   - receipt: The receipt's JSON bytes.
    ///   - keyID: When given, the receipt must name this key id.
    /// - Returns: The verdict; it never throws and never echoes the receipt.
    public func verifyPolicyReceipt(_ receipt: Data, keyID: String? = nil) -> OpenMedPolicyReceiptVerification {
        let parsed: OpenMedPolicyReceipt
        do {
            parsed = try OpenMedPolicyReceipt(jsonData: receipt)
        } catch let error as OpenMedPolicyReceiptError where error.reason == .signatureAlgorithmUnsupported {
            return OpenMedPolicyReceiptVerification(reason: .signatureAlgorithmUnsupported)
        } catch {
            return OpenMedPolicyReceiptVerification(reason: .receiptInvalid)
        }
        let digest = parsed.receiptDigest
        guard let signature = parsed.signature else {
            return OpenMedPolicyReceiptVerification(reason: .receiptUnsigned, receiptDigest: digest)
        }
        if let keyID, !ReceiptJSON.sameKey(keyID, signature.keyID) {
            return OpenMedPolicyReceiptVerification(
                reason: .signatureKeyMismatch, keyID: signature.keyID, receiptDigest: digest)
        }
        let valid = HMAC<SHA256>.isValidAuthenticationCode(
            Self.hexBytes(signature.value), authenticating: parsed.unsignedCanonicalJSON, using: key)
        return OpenMedPolicyReceiptVerification(
            reason: valid ? .verified : .signatureMismatch, keyID: signature.keyID, receiptDigest: digest)
    }

    /// Verifies a policy receipt serialized as a JSON string.
    public func verifyPolicyReceipt(json receipt: String, keyID: String? = nil) -> OpenMedPolicyReceiptVerification {
        verifyPolicyReceipt(Data(receipt.utf8), keyID: keyID)
    }

    private static func hexBytes(_ hex: String) -> Data {
        var bytes = Data()
        var high: UInt8?
        for scalar in hex.unicodeScalars {
            let value = UInt8(scalar.value)
            let nibble = value >= 97 ? value - 87 : value - 48
            if let first = high {
                bytes.append(first << 4 | nibble)
                high = nil
            } else {
                high = nibble
            }
        }
        return bytes
    }
}

// MARK: - JSON bridging

extension OpenMedContractJSONValue {
    /// The value as a strict-parser JSON value.
    var receiptJSON: ReceiptJSON {
        switch self {
        case .null: return .null
        case .bool(let value): return .boolean(value)
        case .integer(let value): return .integer(String(value))
        case .number(let value): return .double(value)
        case .string(let value): return .string(value)
        case .array(let values): return .array(values.map(\.receiptJSON))
        case .object(let members): return .object(members.map { ReceiptJSON.Member(key: $0.key, value: $0.value.receiptJSON) })
        }
    }
}
