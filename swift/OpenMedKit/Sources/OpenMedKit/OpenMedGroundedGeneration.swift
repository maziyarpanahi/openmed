import CryptoKit
import Foundation

/// Fixed, value-free reason codes for grounded-generation envelopes.
///
/// Every case is a Python `GroundedGenerationError.reason_code` value from
/// `openmed.clinical.grounded_generation`. The parser reports the code Python
/// reports for the same document; the shared vectors in
/// `tests/fixtures/parity/grounded_generation_v1.json` pin that. A code never
/// carries the rejected value, field contents, claim text or source text.
public enum OpenMedGroundedGenerationError: String, Error, LocalizedError, Sendable, CaseIterable {
    case abstentionInvalid = "abstention_invalid"
    case abstentionRequired = "abstention_required"
    case abstentionWithClaims = "abstention_with_claims"
    case capabilityInvalid = "capability_invalid"
    case claimInvalid = "claim_invalid"
    case claimLimitExceeded = "claim_limit_exceeded"
    case claimTextInvalid = "claim_text_invalid"
    case claimUnbound = "claim_unbound"
    case claimsInvalid = "claims_invalid"
    case evidenceInvalid = "evidence_invalid"
    case evidenceLimitExceeded = "evidence_limit_exceeded"
    case fieldMissing = "field_missing"
    case fieldNull = "field_null"
    case fieldUnknown = "field_unknown"
    case noticeInvalid = "notice_invalid"
    /// The bytes are not one strict JSON object: invalid JSON or UTF-8, a
    /// duplicate key, a non-integer number, or a document past the kit bounds.
    case recordInvalid = "record_invalid"
    case referenceForeignSource = "reference_foreign_source"
    case referenceKindMismatch = "reference_kind_mismatch"
    /// A source text does not match the artifact the evidence references.
    case referenceMismatch = "reference_mismatch"
    case referenceOutOfBounds = "reference_out_of_bounds"
    case regulatoryTierInvalid = "regulatory_tier_invalid"
    case reviewRequired = "review_required"
    case schemaVersionUnsupported = "schema_version_unsupported"
    case sourceInvalid = "source_invalid"
    case supportInvalid = "support_invalid"
    case verificationInvalid = "verification_invalid"
    case withheldInvalid = "withheld_invalid"

    public var errorDescription: String? { rawValue }
}

/// Value-free descriptor of the one artifact an envelope's claims may cite.
///
/// A text source is described by the SHA-256 of its UTF-8 bytes and its length
/// in Unicode scalars; an image source by the SHA-256 of its encoded bytes, its
/// pixel size and media type. The content itself is never stored.
public struct OpenMedGroundingSource: Sendable, Hashable {
    /// Kind of source artifact.
    public enum Kind: String, Sendable, CaseIterable {
        case text
        case image
    }

    /// Image media types a source may declare.
    public static let imageMediaTypes: Set<String> = ["image/jpeg", "image/png", "image/webp"]
    /// Largest image edge in pixels.
    public static let maximumImageEdge = 65_536

    public let kind: Kind
    /// `sha256:<hex>` of the UTF-8 text or of the encoded image.
    public let digest: String
    /// Text length in Unicode scalars; `nil` for images.
    public let length: Int?
    /// Image width in pixels; `nil` for text.
    public let width: Int?
    /// Image height in pixels; `nil` for text.
    public let height: Int?
    /// Encoded image media type; `nil` for text.
    public let mediaType: String?

    /// Opaque `src_<hex>` locator every evidence reference into this source carries.
    public var locator: String { "src_" + digest.dropFirst(GroundedSyntax.sha256Prefix.count) }

    private init(kind: Kind, digest: String, length: Int?, width: Int?, height: Int?, mediaType: String?) {
        self.kind = kind
        self.digest = digest
        self.length = length
        self.width = width
        self.height = height
        self.mediaType = mediaType
    }

    /// Describes a text source by its digest and Unicode scalar length.
    ///
    /// - Parameter text: The exact source text the claims cite. It is hashed
    ///   and measured, never stored.
    public static func text(_ text: String) -> Self {
        Self(
            kind: .text, digest: GroundedSyntax.sha256(text), length: text.unicodeScalars.count,
            width: nil, height: nil, mediaType: nil)
    }

    /// Describes an encoded image source.
    ///
    /// - Parameters:
    ///   - digest: SHA-256 of the encoded bytes, bare lowercase hex or `sha256:<hex>`.
    ///   - width: Width in pixels, 1 to ``maximumImageEdge``.
    ///   - height: Height in pixels, 1 to ``maximumImageEdge``.
    ///   - mediaType: `image/png`, `image/jpeg` or `image/webp`.
    /// - Throws: ``OpenMedGroundedGenerationError/sourceInvalid``.
    public static func image(digest: String, width: Int, height: Int, mediaType: String) throws -> Self {
        let prefixed = GroundedSyntax.isHex64(digest) ? GroundedSyntax.sha256Prefix + digest : digest
        guard GroundedSyntax.isSHA256(prefixed), (1...maximumImageEdge).contains(width),
            (1...maximumImageEdge).contains(height), imageMediaTypes.contains(mediaType)
        else { throw OpenMedGroundedGenerationError.sourceInvalid }
        return Self(kind: .image, digest: prefixed, length: nil, width: width, height: height, mediaType: mediaType)
    }

    fileprivate static func parse(_ value: GroundedJSON) throws -> Self {
        guard case .object(let payload) = value else { throw OpenMedGroundedGenerationError.sourceInvalid }
        let isText = payload["kind"] == .string(Kind.text.rawValue)
        try GroundedJSON.requireKeys(
            payload, required: isText ? ["digest", "kind", "length"] : ["digest", "height", "kind", "media_type", "width"])
        guard case .string(let rawKind)? = payload["kind"], let kind = Kind(rawValue: rawKind),
            case .string(let digest)? = payload["digest"], GroundedSyntax.isSHA256(digest)
        else { throw OpenMedGroundedGenerationError.sourceInvalid }
        if kind == .text {
            guard let length = payload["length"]?.int(in: 0...GroundedSyntax.maximumSafeInteger) else {
                throw OpenMedGroundedGenerationError.sourceInvalid
            }
            return Self(kind: .text, digest: digest, length: length, width: nil, height: nil, mediaType: nil)
        }
        let edges = 1...Int64(maximumImageEdge)
        guard let width = payload["width"]?.int(in: edges), let height = payload["height"]?.int(in: edges),
            case .string(let mediaType)? = payload["media_type"], imageMediaTypes.contains(mediaType)
        else { throw OpenMedGroundedGenerationError.sourceInvalid }
        return Self(kind: .image, digest: digest, length: nil, width: width, height: height, mediaType: mediaType)
    }

    fileprivate var json: GroundedJSON {
        switch kind {
        case .text:
            return .object(["digest": .string(digest), "kind": .string(kind.rawValue), "length": .integer(Int64(length ?? 0))])
        case .image:
            return .object([
                "digest": .string(digest), "height": .integer(Int64(height ?? 0)), "kind": .string(kind.rawValue),
                "media_type": .string(mediaType ?? ""), "width": .integer(Int64(width ?? 0)),
            ])
        }
    }
}

/// A half-open pixel rectangle inside an image source.
public struct OpenMedGroundedBox: Sendable, Hashable {
    public let x0: Int
    public let y0: Int
    public let x1: Int
    public let y1: Int

    public init(x0: Int, y0: Int, x1: Int, y1: Int) {
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
    }

    fileprivate var isValid: Bool {
        let range = 0...OpenMedGroundingSource.maximumImageEdge
        return [x0, y0, x1, y1].allSatisfy(range.contains) && x0 < x1 && y0 < y1
    }
}

/// One evidence reference a claim cites, as a value-free `EvidenceRef`.
///
/// A text reference (`kind == .textSpan`) holds half-open Unicode scalar
/// offsets into the source and the SHA-256 of the covered text. An image
/// reference (`kind == .digest`) holds the whole-image digest and a ``box``.
/// Both carry the source's opaque ``locator``, never text, a path or a URL.
public struct OpenMedGroundedEvidence: Sendable, Hashable {
    /// `EvidenceRef` kind.
    public enum Kind: String, Sendable, CaseIterable {
        case digest
        case textSpan = "text_span"
    }

    public let kind: Kind
    /// `text` for text spans, `image` for image regions.
    public let evidenceType: String
    /// `sha256:` or keyed `hmac-sha256:` digest of the referenced content.
    public let digest: String
    /// Opaque `src_<hex>` locator of the source artifact.
    public let locator: String
    /// Optional media type of the referenced bytes.
    public let mediaType: String?
    /// Optional controlled schema identifier of the referenced document.
    public let evidenceSchema: String?
    /// Inclusive Unicode scalar start of a text span; `nil` for images.
    public let start: Int?
    /// Exclusive Unicode scalar end of a text span; `nil` for images.
    public let end: Int?
    /// Pixel rectangle of an image reference; `nil` for text spans.
    public let box: OpenMedGroundedBox?

    private init(
        kind: Kind, evidenceType: String, digest: String, locator: String, mediaType: String?,
        evidenceSchema: String?, start: Int?, end: Int?, box: OpenMedGroundedBox?
    ) {
        self.kind = kind
        self.evidenceType = evidenceType
        self.digest = digest
        self.locator = locator
        self.mediaType = mediaType
        self.evidenceSchema = evidenceSchema
        self.start = start
        self.end = end
        self.box = box
    }

    /// References `text[start..<end]`, in Unicode scalars, without keeping the text.
    ///
    /// - Parameters:
    ///   - text: The exact source text.
    ///   - start: Inclusive Unicode scalar offset.
    ///   - end: Exclusive Unicode scalar offset, greater than `start`.
    ///   - source: The descriptor of `text` when the caller already built one.
    /// - Throws: ``OpenMedGroundedGenerationError/referenceOutOfBounds`` for
    ///   offsets outside `text`, ``OpenMedGroundedGenerationError/referenceMismatch``
    ///   when `source` does not describe a text of the same length.
    public static func textSpan(in text: String, start: Int, end: Int, source: OpenMedGroundingSource? = nil) throws -> Self {
        let scalars = Array(text.unicodeScalars)
        let described = source ?? OpenMedGroundingSource.text(text)
        guard described.kind == .text, described.length == scalars.count else {
            throw OpenMedGroundedGenerationError.referenceMismatch
        }
        guard start >= 0, end >= 1, start < end, end <= scalars.count else {
            throw OpenMedGroundedGenerationError.referenceOutOfBounds
        }
        let covered = String(String.UnicodeScalarView(scalars[start..<end]))
        return Self(
            kind: .textSpan, evidenceType: GroundedSyntax.textEvidenceType, digest: GroundedSyntax.sha256(covered),
            locator: described.locator, mediaType: nil, evidenceSchema: nil, start: start, end: end, box: nil)
    }

    /// References a pixel rectangle of an image source.
    ///
    /// - Throws: ``OpenMedGroundedGenerationError/referenceKindMismatch`` for a
    ///   text source, ``OpenMedGroundedGenerationError/evidenceInvalid`` for an
    ///   empty or inverted box, ``OpenMedGroundedGenerationError/referenceOutOfBounds``
    ///   for a box outside the image.
    public static func imageRegion(of source: OpenMedGroundingSource, box: OpenMedGroundedBox) throws -> Self {
        guard source.kind == .image else { throw OpenMedGroundedGenerationError.referenceKindMismatch }
        guard box.isValid else { throw OpenMedGroundedGenerationError.evidenceInvalid }
        let evidence = Self(
            kind: .digest, evidenceType: GroundedSyntax.imageEvidenceType, digest: source.digest,
            locator: source.locator, mediaType: source.mediaType, evidenceSchema: nil, start: nil, end: nil, box: box)
        try evidence.check(against: source)
        return evidence
    }

    /// The source text a text-span reference covers, sliced by Unicode scalars.
    ///
    /// - Parameter source: The exact source text the envelope was built from.
    /// - Throws: ``OpenMedGroundedGenerationError/referenceKindMismatch`` for an
    ///   image reference, ``OpenMedGroundedGenerationError/referenceMismatch``
    ///   when `source` is not the referenced artifact,
    ///   ``OpenMedGroundedGenerationError/referenceOutOfBounds`` when the span
    ///   lies outside it.
    public func coveredText(in source: String) throws -> String {
        let scalars = try resolvedScalars(in: source)
        return String(String.UnicodeScalarView(scalars[(start ?? 0)..<(end ?? 0)]))
    }

    /// The UTF-16 range of a text-span reference, for `NSString` and UIKit APIs.
    ///
    /// Public offsets stay Unicode scalars; convert only at the platform boundary.
    /// - Throws: The same codes as ``coveredText(in:)``.
    public func utf16Range(in source: String) throws -> Range<Int> {
        let scalars = try resolvedScalars(in: source)
        func utf16(_ offset: Int) -> Int { scalars[..<offset].reduce(0) { $0 + UTF16.width($1) } }
        return utf16(start ?? 0)..<utf16(end ?? 0)
    }

    private func resolvedScalars(in source: String) throws -> [Unicode.Scalar] {
        guard kind == .textSpan, let start, let end else { throw OpenMedGroundedGenerationError.referenceKindMismatch }
        guard OpenMedGroundingSource.text(source).locator == locator else {
            throw OpenMedGroundedGenerationError.referenceMismatch
        }
        let scalars = Array(source.unicodeScalars)
        guard start < end, end <= scalars.count else { throw OpenMedGroundedGenerationError.referenceOutOfBounds }
        return scalars
    }

    fileprivate func check(against source: OpenMedGroundingSource) throws {
        guard locator == source.locator else { throw OpenMedGroundedGenerationError.referenceForeignSource }
        switch source.kind {
        case .text:
            guard kind == .textSpan else { throw OpenMedGroundedGenerationError.referenceKindMismatch }
            guard let end, let length = source.length, end <= length else {
                throw OpenMedGroundedGenerationError.referenceOutOfBounds
            }
        case .image:
            guard kind == .digest else { throw OpenMedGroundedGenerationError.referenceKindMismatch }
            guard digest == source.digest else { throw OpenMedGroundedGenerationError.referenceForeignSource }
            guard let box, let width = source.width, let height = source.height, box.x1 <= width, box.y1 <= height else {
                throw OpenMedGroundedGenerationError.referenceOutOfBounds
            }
        }
    }

    /// Python `GroundedEvidence.from_dict`: `EvidenceRef` failures collapse to
    /// `evidence_invalid`, exactly as Python maps `EvidenceRefError`.
    fileprivate static func parse(_ value: GroundedJSON) throws -> Self {
        guard case .object(let payload) = value else { throw OpenMedGroundedGenerationError.evidenceInvalid }
        try GroundedJSON.requireKeys(payload, required: ["ref"], optional: ["box"])
        guard let ref = parseReference(payload["ref"]) else { throw OpenMedGroundedGenerationError.evidenceInvalid }
        var box: OpenMedGroundedBox?
        if let raw = payload["box"] {
            guard case .array(let items) = raw else { throw OpenMedGroundedGenerationError.evidenceInvalid }
            let edges = 0...Int64(OpenMedGroundingSource.maximumImageEdge)
            let values = items.compactMap { $0.int(in: edges) }
            guard items.count == 4, values.count == 4 else { throw OpenMedGroundedGenerationError.evidenceInvalid }
            box = OpenMedGroundedBox(x0: values[0], y0: values[1], x1: values[2], y1: values[3])
        }
        guard let locator = ref.locator else { throw OpenMedGroundedGenerationError.evidenceInvalid }
        switch ref.kind {
        case .textSpan:
            guard ref.evidenceType == GroundedSyntax.textEvidenceType, box == nil else {
                throw OpenMedGroundedGenerationError.evidenceInvalid
            }
        case .digest:
            guard ref.evidenceType == GroundedSyntax.imageEvidenceType, let box, box.isValid else {
                throw OpenMedGroundedGenerationError.evidenceInvalid
            }
        }
        return Self(
            kind: ref.kind, evidenceType: ref.evidenceType, digest: ref.digest, locator: locator,
            mediaType: ref.mediaType, evidenceSchema: ref.evidenceSchema, start: ref.start, end: ref.end, box: box)
    }

    private struct Reference {
        let kind: Kind
        let evidenceType: String
        let digest: String
        let locator: String?
        let mediaType: String?
        let evidenceSchema: String?
        let start: Int?
        let end: Int?
    }

    /// Python `EvidenceRef.from_dict` and its constructor checks.
    private static func parseReference(_ value: GroundedJSON?) -> Reference? {
        guard case .object(let payload)? = value else { return nil }
        let required: Set<String> = ["digest", "evidence_type", "kind", "schema_version"]
        let optional: Set<String> = ["evidence_schema", "location", "locator", "media_type"]
        guard Set(payload.keys).isSubset(of: required.union(optional)), required.isSubset(of: Set(payload.keys)),
            !optional.contains(where: { payload[$0] == .null })
        else { return nil }
        func optionalString(_ key: String, _ valid: (String) -> Bool) -> String?? {
            guard let raw = payload[key] else { return .some(nil) }
            guard case .string(let text) = raw, valid(text) else { return nil }
            return .some(text)
        }
        guard payload["schema_version"]?.int(in: 1...1) != nil,
            case .string(let rawKind)? = payload["kind"], let kind = Kind(rawValue: rawKind),
            case .string(let evidenceType)? = payload["evidence_type"], GroundedSyntax.isToken(evidenceType),
            case .string(let digest)? = payload["digest"], GroundedSyntax.isEvidenceDigest(digest),
            let mediaType = optionalString("media_type", GroundedSyntax.isMediaType),
            let evidenceSchema = optionalString("evidence_schema", GroundedSyntax.isSchemaID),
            let locator = optionalString("locator", GroundedSyntax.isLocator)
        else { return nil }
        var start: Int?
        var end: Int?
        switch kind {
        case .digest:
            guard payload["location"] == nil else { return nil }
        case .textSpan:
            guard case .object(let location)? = payload["location"], Set(location.keys) == ["end", "start"],
                let first = location["start"]?.int(in: 0...GroundedSyntax.maximumSafeInteger),
                let last = location["end"]?.int(in: 0...GroundedSyntax.maximumSafeInteger), first < last
            else { return nil }
            start = first
            end = last
        }
        return Reference(
            kind: kind, evidenceType: evidenceType, digest: digest, locator: locator, mediaType: mediaType,
            evidenceSchema: evidenceSchema, start: start, end: end)
    }

    fileprivate var json: GroundedJSON {
        var ref: [String: GroundedJSON] = [
            "digest": .string(digest), "evidence_type": .string(evidenceType), "kind": .string(kind.rawValue),
            "locator": .string(locator), "schema_version": .integer(1),
        ]
        if let evidenceSchema { ref["evidence_schema"] = .string(evidenceSchema) }
        if let mediaType { ref["media_type"] = .string(mediaType) }
        if let start, let end { ref["location"] = .object(["end": .integer(Int64(end)), "start": .integer(Int64(start))]) }
        var payload: [String: GroundedJSON] = ["ref": .object(ref)]
        if let box {
            payload["box"] = .array([box.x0, box.y0, box.x1, box.y1].map { .integer(Int64($0)) })
        }
        return .object(payload)
    }
}

/// One generated claim bound to evidence in the envelope's source.
///
/// ``text`` is protected in-memory output: it is never encoded, and
/// `description`, `debugDescription` and the reflection mirror omit it. A
/// claim parsed from the value-free JSON form has `text == nil`.
public struct OpenMedGroundedClaim: Sendable, Hashable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    /// Support state of a claim.
    public enum Support: String, Sendable, CaseIterable {
        /// No entailment check ran.
        case unverified
        case supported
        case contradicted
        case unresolved
    }

    /// Largest claim text, in Unicode scalars.
    public static let maximumTextScalars = 65_536

    /// Protected claim text; `nil` for a claim parsed from JSON. Never log it.
    public let text: String?
    /// One or more distinct evidence references, in first-seen order.
    public let evidence: [OpenMedGroundedEvidence]
    public let support: Support
    /// Optional controlled token naming the schema field or class the claim fills.
    public let claimClass: String?
    /// `sha256:<hex>` of the UTF-8 claim text.
    public let claimDigest: String

    public var description: String { "OpenMedGroundedClaim(evidence: \(evidence.count), support: \(support.rawValue))" }
    public var debugDescription: String { description }
    public var customMirror: Mirror {
        Mirror(self, children: ["evidence": evidence.count, "support": support.rawValue], displayStyle: .struct)
    }

    /// Creates a claim from generated text, computing its digest.
    ///
    /// - Parameters:
    ///   - text: Protected claim text: not blank, at most ``maximumTextScalars`` scalars.
    ///   - evidence: One or more references; duplicates are dropped in order.
    ///   - support: The claim's support state.
    ///   - claimClass: Optional controlled token such as `medication`.
    /// - Throws: ``OpenMedGroundedGenerationError/claimTextInvalid``,
    ///   ``OpenMedGroundedGenerationError/claimUnbound``,
    ///   ``OpenMedGroundedGenerationError/evidenceLimitExceeded`` or
    ///   ``OpenMedGroundedGenerationError/claimInvalid``.
    public init(text: String, evidence: [OpenMedGroundedEvidence], support: Support = .unverified, claimClass: String? = nil) throws {
        guard !GroundedSyntax.isBlank(text), text.unicodeScalars.count <= Self.maximumTextScalars else {
            throw OpenMedGroundedGenerationError.claimTextInvalid
        }
        try self.init(text: text, claimDigest: GroundedSyntax.sha256(text), evidence: evidence, support: support, claimClass: claimClass)
    }

    private init(text: String?, claimDigest: String, evidence: [OpenMedGroundedEvidence], support: Support, claimClass: String?) throws {
        var seen: Set<OpenMedGroundedEvidence> = []
        let unique = evidence.filter { seen.insert($0).inserted }
        guard !unique.isEmpty else { throw OpenMedGroundedGenerationError.claimUnbound }
        guard unique.count <= OpenMedGroundedGeneration.maximumEvidencePerClaim else {
            throw OpenMedGroundedGenerationError.evidenceLimitExceeded
        }
        if let claimClass, !GroundedSyntax.isToken(claimClass) { throw OpenMedGroundedGenerationError.claimInvalid }
        self.text = text
        self.claimDigest = claimDigest
        self.evidence = unique
        self.support = support
        self.claimClass = claimClass
    }

    /// Python `GroundedClaim.from_dict` followed by its constructor checks, in order.
    fileprivate static func parse(_ value: GroundedJSON) throws -> Self {
        guard case .object(let payload) = value else { throw OpenMedGroundedGenerationError.claimInvalid }
        try GroundedJSON.requireKeys(payload, required: ["claim_digest", "evidence", "support"], optional: ["claim_class"])
        guard case .array(let rawEvidence)? = payload["evidence"] else { throw OpenMedGroundedGenerationError.evidenceInvalid }
        let evidence = try rawEvidence.map(OpenMedGroundedEvidence.parse)
        guard case .string(let digest)? = payload["claim_digest"], GroundedSyntax.isSHA256(digest) else {
            throw OpenMedGroundedGenerationError.claimInvalid
        }
        var seen: Set<OpenMedGroundedEvidence> = []
        let unique = evidence.filter { seen.insert($0).inserted }
        guard !unique.isEmpty else { throw OpenMedGroundedGenerationError.claimUnbound }
        guard unique.count <= OpenMedGroundedGeneration.maximumEvidencePerClaim else {
            throw OpenMedGroundedGenerationError.evidenceLimitExceeded
        }
        guard case .string(let rawSupport)? = payload["support"], let support = Support(rawValue: rawSupport) else {
            throw OpenMedGroundedGenerationError.supportInvalid
        }
        var claimClass: String?
        if let raw = payload["claim_class"] {
            guard case .string(let token) = raw, GroundedSyntax.isToken(token) else {
                throw OpenMedGroundedGenerationError.claimInvalid
            }
            claimClass = token
        }
        return try Self(text: nil, claimDigest: digest, evidence: unique, support: support, claimClass: claimClass)
    }

    fileprivate var json: GroundedJSON {
        var payload: [String: GroundedJSON] = [
            "claim_digest": .string(claimDigest), "evidence": .array(evidence.map(\.json)),
            "support": .string(support.rawValue),
        ]
        if let claimClass { payload["claim_class"] = .string(claimClass) }
        return .object(payload)
    }
}

/// Released generated claims bound to source evidence, or an abstention.
///
/// The Swift mirror of Python `openmed.clinical.grounded_generation.GroundedGeneration`.
/// Every released claim cites at least one in-bounds reference into the one
/// ``source`` and none into another artifact; released claims carry the
/// support state of ``verification``; an envelope releases claims or abstains,
/// never both and never neither; ``regulatoryTier`` is required and ``notice``
/// is the published notice for that tier; ``reviewRequired`` is always true.
///
/// ``init(json:)`` parses the value-free JSON form with the same checks, in the
/// same order and with the same reason codes as Python's `from_json`, and
/// ``canonicalJSON()`` re-encodes it byte for byte as Python's `to_json()`
/// (RFC 8785). The JSON carries offsets, digests, counts and controlled codes
/// only, never claim or source text. Nothing here calls a model or the network,
/// and an envelope never triggers a clinical action: it always requires review.
public struct OpenMedGroundedGeneration: Sendable, Equatable, Encodable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    /// How released claims were checked.
    public enum Verification: String, Sendable, CaseIterable {
        /// No entailment check ran; released claims are `unverified`.
        case none
        /// A caller-supplied local NLI check ran; released claims are `supported`.
        case localNLI = "local_nli"

        fileprivate var releasedSupport: OpenMedGroundedClaim.Support { self == .none ? .unverified : .supported }
    }

    /// Fixed reasons a generated claim is withheld, in serialized order.
    public enum WithheldReason: String, Sendable, CaseIterable {
        case contradicted
        case foreignSource = "foreign_source"
        case quoteAmbiguous = "quote_ambiguous"
        case quoteNotFound = "quote_not_found"
        case uncited
        case unresolved
    }

    /// Envelope schema version.
    public static let schemaVersion = 1
    /// Most claims one envelope releases.
    public static let maximumClaims = 256
    /// Most distinct evidence references one claim cites.
    public static let maximumEvidencePerClaim = 64
    /// Largest JSON document ``init(json:)`` reads, in bytes.
    public static let maximumDocumentBytes = 16 * 1_048_576
    /// Deepest JSON nesting ``init(json:)`` reads.
    public static let maximumNestingDepth = 64

    /// Controlled capability code, for example `brief`, `generate_text` or `visual_qa`.
    public let capability: String
    public let regulatoryTier: OpenMedRegulatoryTier
    public let source: OpenMedGroundingSource
    public let claims: [OpenMedGroundedClaim]
    /// Withheld-claim counts for every reason, zero-filled.
    public let withheld: [WithheldReason: Int]
    /// Shared abstention record; present exactly when no claim is released.
    public let abstention: MultimodalAbstentionRecord?
    public let verification: Verification
    /// Published notice for ``regulatoryTier``.
    public let notice: OpenMedDisclaimer

    /// Always true: generated output never bypasses human review.
    public var reviewRequired: Bool { true }
    /// Whether at least one claim is released.
    public var released: Bool { !claims.isEmpty }
    /// Total withheld claims across every reason.
    public var withheldTotal: Int { withheld.values.reduce(0, +) }

    public var description: String {
        "OpenMedGroundedGeneration(claims: \(claims.count), withheld: \(withheldTotal), abstained: \(abstention != nil), reviewRequired: true)"
    }
    public var debugDescription: String { description }
    public var customMirror: Mirror {
        Mirror(
            self,
            children: ["claims": claims.count, "withheld": withheldTotal, "abstained": abstention != nil, "reviewRequired": true],
            displayStyle: .struct)
    }

    /// Builds an envelope on device and checks every invariant.
    ///
    /// - Parameters:
    ///   - capability: Controlled capability code.
    ///   - regulatoryTier: Declared tier; `.unknown` is refused.
    ///   - source: The one artifact claims may cite.
    ///   - claims: Released claims, at most ``maximumClaims``.
    ///   - withheld: Withheld-claim counts by reason; missing reasons are zero.
    ///   - abstention: Required when `claims` is empty, refused otherwise.
    ///   - verification: How released claims were checked.
    ///   - notice: A published notice for the tier; the tier's notice when `nil`.
    /// - Throws: ``OpenMedGroundedGenerationError`` with the code Python raises.
    public init(
        capability: String,
        regulatoryTier: OpenMedRegulatoryTier,
        source: OpenMedGroundingSource,
        claims: [OpenMedGroundedClaim],
        withheld: [WithheldReason: Int] = [:],
        abstention: MultimodalAbstentionRecord? = nil,
        verification: Verification = .none,
        notice: OpenMedDisclaimer? = nil
    ) throws {
        guard GroundedSyntax.isCapability(capability) else { throw OpenMedGroundedGenerationError.capabilityInvalid }
        guard regulatoryTier != .unknown else { throw OpenMedGroundedGenerationError.regulatoryTierInvalid }
        let resolved = try Self.resolveNotice(notice, tier: regulatoryTier)
        guard claims.count <= Self.maximumClaims else { throw OpenMedGroundedGenerationError.claimLimitExceeded }
        try Self.checkClaims(claims, source: source, verification: verification)
        var counts: [WithheldReason: Int] = [:]
        for reason in WithheldReason.allCases {
            let count = withheld[reason] ?? 0
            guard (0...Int(clamping: GroundedSyntax.maximumSafeInteger)).contains(count) else {
                throw OpenMedGroundedGenerationError.withheldInvalid
            }
            counts[reason] = count
        }
        try Self.checkAbstention(abstention, released: !claims.isEmpty)
        self.capability = capability
        self.regulatoryTier = regulatoryTier
        self.source = source
        self.claims = claims
        self.withheld = counts
        self.abstention = abstention
        self.verification = verification
        self.notice = resolved
    }

    /// Parses the strict value-free JSON form; parsed claims carry `text == nil`.
    ///
    /// Duplicate keys, unknown or missing members, `null` members, non-integer
    /// numbers, documents over ``maximumDocumentBytes`` or nested deeper than
    /// ``maximumNestingDepth``, and offsets past the declared source length are
    /// refused with a fixed code.
    ///
    /// - Parameter json: UTF-8 JSON object text.
    /// - Throws: ``OpenMedGroundedGenerationError``; the error never carries input.
    public init(json: Data) throws {
        guard json.count <= Self.maximumDocumentBytes else { throw OpenMedGroundedGenerationError.recordInvalid }
        let root = try GroundedJSON.parse(json, maximumDepth: Self.maximumNestingDepth)
        guard case .object(let payload) = root else { throw OpenMedGroundedGenerationError.recordInvalid }
        try GroundedJSON.requireKeys(
            payload,
            required: [
                "capability", "claims", "notice", "regulatory_tier", "review_required", "schema_version", "source",
                "verification", "withheld",
            ],
            optional: ["abstention"])
        guard case .array(let rawClaims)? = payload["claims"] else { throw OpenMedGroundedGenerationError.claimsInvalid }
        guard rawClaims.count <= Self.maximumClaims else { throw OpenMedGroundedGenerationError.claimLimitExceeded }
        guard case .object(let rawWithheld)? = payload["withheld"],
            Set(rawWithheld.keys) == Set(WithheldReason.allCases.map(\.rawValue))
        else { throw OpenMedGroundedGenerationError.withheldInvalid }
        let abstention = try payload["abstention"].map(Self.parseAbstention)
        guard case .string(let rawTier)? = payload["regulatory_tier"] else {
            throw OpenMedGroundedGenerationError.regulatoryTierInvalid
        }
        guard let tier = OpenMedRegulatoryTier(rawValue: rawTier), tier != .unknown else {
            throw OpenMedGroundedGenerationError.regulatoryTierInvalid
        }
        let source = try OpenMedGroundingSource.parse(payload["source"] ?? .null)
        let claims = try rawClaims.map(OpenMedGroundedClaim.parse)
        let notice = try Self.parseNotice(payload["notice"] ?? .null)
        // Python's constructor checks follow, in its order.
        guard payload["schema_version"]?.int(in: 1...1) != nil else {
            throw OpenMedGroundedGenerationError.schemaVersionUnsupported
        }
        guard case .string(let capability)? = payload["capability"], GroundedSyntax.isCapability(capability) else {
            throw OpenMedGroundedGenerationError.capabilityInvalid
        }
        let resolved = try Self.resolveNotice(notice, tier: tier)
        guard payload["review_required"] == .boolean(true) else { throw OpenMedGroundedGenerationError.reviewRequired }
        guard case .string(let rawVerification)? = payload["verification"],
            let verification = Verification(rawValue: rawVerification)
        else { throw OpenMedGroundedGenerationError.verificationInvalid }
        try Self.checkClaims(claims, source: source, verification: verification)
        var counts: [WithheldReason: Int] = [:]
        for reason in WithheldReason.allCases {
            guard let count = rawWithheld[reason.rawValue]?.int(in: 0...GroundedSyntax.maximumSafeInteger) else {
                throw OpenMedGroundedGenerationError.withheldInvalid
            }
            counts[reason] = count
        }
        try Self.checkAbstention(abstention, released: !claims.isEmpty)
        self.capability = capability
        self.regulatoryTier = tier
        self.source = source
        self.claims = claims
        self.withheld = counts
        self.abstention = abstention
        self.verification = verification
        self.notice = resolved
    }

    /// Parses UTF-8 JSON text; see ``init(json:)``.
    public init(json: String) throws {
        try self.init(json: Data(json.utf8))
    }

    /// RFC 8785 canonical JSON, byte-identical to Python's `to_json()`.
    public func canonicalJSON() -> Data { Data(json.canonical().utf8) }

    /// `sha256:<hex>` of ``canonicalJSON()``, equal to Python's `envelope_digest`.
    public var envelopeDigest: String { GroundedSyntax.sha256(canonicalJSON()) }

    /// Encodes the same value-free members as ``canonicalJSON()``; claim text is never encoded.
    public func encode(to encoder: Encoder) throws {
        try json.encode(to: encoder)
    }

    private var json: GroundedJSON {
        var payload: [String: GroundedJSON] = [
            "capability": .string(capability),
            "claims": .array(claims.map(\.json)),
            "notice": .object(["notice_id": .string(notice.id), "version_digest": .string(notice.versionDigest)]),
            "regulatory_tier": .string(regulatoryTier.rawValue),
            "review_required": .boolean(true),
            "schema_version": .integer(Int64(Self.schemaVersion)),
            "source": source.json,
            "verification": .string(verification.rawValue),
            "withheld": .object(
                Dictionary(uniqueKeysWithValues: WithheldReason.allCases.map { ($0.rawValue, .integer(Int64(withheld[$0] ?? 0))) })
            ),
        ]
        if let abstention {
            payload["abstention"] = .object([
                "reason": .string(abstention.reason.rawValue), "schema_version": .integer(Int64(abstention.schemaVersion)),
                "stage": .string(abstention.stage.rawValue),
            ])
        }
        return .object(payload)
    }

    private static func checkClaims(_ claims: [OpenMedGroundedClaim], source: OpenMedGroundingSource, verification: Verification) throws {
        for claim in claims {
            guard claim.support == verification.releasedSupport else { throw OpenMedGroundedGenerationError.supportInvalid }
            for evidence in claim.evidence { try evidence.check(against: source) }
        }
    }

    private static func checkAbstention(_ abstention: MultimodalAbstentionRecord?, released: Bool) throws {
        if abstention != nil, released { throw OpenMedGroundedGenerationError.abstentionWithClaims }
        if abstention == nil, !released { throw OpenMedGroundedGenerationError.abstentionRequired }
    }

    private static func resolveNotice(_ notice: OpenMedDisclaimer?, tier: OpenMedRegulatoryTier) throws -> OpenMedDisclaimer {
        do {
            guard let notice else { return try OpenMedDisclaimer.forTier(tier) }
            guard try OpenMedDisclaimer.notice(id: notice.id) == notice, notice.tier == tier else {
                throw OpenMedGroundedGenerationError.noticeInvalid
            }
            return notice
        } catch {
            throw OpenMedGroundedGenerationError.noticeInvalid
        }
    }

    private static func parseNotice(_ value: GroundedJSON) throws -> OpenMedDisclaimer {
        guard case .object(let payload) = value else { throw OpenMedGroundedGenerationError.noticeInvalid }
        try GroundedJSON.requireKeys(payload, required: ["notice_id", "version_digest"])
        guard case .string(let id)? = payload["notice_id"], let notice = try? OpenMedDisclaimer.notice(id: id),
            payload["version_digest"] == .string(notice.versionDigest)
        else { throw OpenMedGroundedGenerationError.noticeInvalid }
        return notice
    }

    /// Python `AbstentionRecord.from_dict` at the latest reader version.
    private static func parseAbstention(_ value: GroundedJSON) throws -> MultimodalAbstentionRecord {
        guard case .object(let fields) = value, Set(fields.keys) == ["reason", "schema_version", "stage"],
            let version = fields["schema_version"]?.int(in: Int64.min...Int64(MultimodalAbstentionRecord.latestSchemaVersion)),
            case .string(let rawStage)? = fields["stage"], let stage = MultimodalAbstentionStage(rawValue: rawStage),
            case .string(let rawReason)? = fields["reason"], let reason = MultimodalAbstentionReason(rawValue: rawReason),
            version == reason.schemaVersion, let record = try? MultimodalAbstentionRecord(stage: stage, reason: reason)
        else { throw OpenMedGroundedGenerationError.abstentionInvalid }
        return record
    }
}

/// Fixed grammars shared with the Python envelope.
private enum GroundedSyntax {
    static let sha256Prefix = "sha256:"
    static let maximumSafeInteger: Int64 = 9_007_199_254_740_991
    static let textEvidenceType = "text"
    static let imageEvidenceType = "image"

    static func sha256(_ text: String) -> String { sha256(Data(text.utf8)) }

    static func sha256(_ data: Data) -> String {
        sha256Prefix + SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func all(_ bytes: Substring.UTF8View, _ allowed: (UInt8) -> Bool) -> Bool { bytes.allSatisfy(allowed) }
    private static func isLower(_ byte: UInt8) -> Bool { (97...122).contains(byte) }
    private static func isDigit(_ byte: UInt8) -> Bool { (48...57).contains(byte) }
    private static func isHex(_ byte: UInt8) -> Bool { isDigit(byte) || (97...102).contains(byte) }

    static func isHex64(_ text: String) -> Bool { text.utf8.count == 64 && text.utf8.allSatisfy(isHex) }

    static func isSHA256(_ text: String) -> Bool {
        text.hasPrefix(sha256Prefix) && isHex64(String(text.dropFirst(sha256Prefix.count)))
    }

    /// `(?:sha256|hmac-sha256):[0-9a-f]{64}`
    static func isEvidenceDigest(_ text: String) -> Bool {
        isSHA256(text) || (text.hasPrefix("hmac-sha256:") && isHex64(String(text.dropFirst("hmac-sha256:".count))))
    }

    /// `[a-z][a-z0-9_]{0,63}`
    static func isToken(_ text: String) -> Bool { isToken(Substring(text)) }

    private static func isToken(_ text: Substring) -> Bool {
        let bytes = text.utf8
        guard let first = bytes.first, isLower(first), bytes.count <= 64 else { return false }
        return all(bytes.dropFirst()) { isLower($0) || isDigit($0) || $0 == 95 }
    }

    /// `[a-z][a-z0-9_]{0,63}(?:\.[a-z][a-z0-9_]{0,63})?`
    static func isCapability(_ text: String) -> Bool {
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        return (1...2).contains(parts.count) && parts.allSatisfy(isToken)
    }

    /// `[a-z][a-z0-9_.-]{0,127}`
    static func isSchemaID(_ text: String) -> Bool {
        let bytes = Substring(text).utf8
        guard let first = bytes.first, isLower(first), bytes.count <= 128 else { return false }
        return all(bytes.dropFirst()) { isLower($0) || isDigit($0) || $0 == 95 || $0 == 46 || $0 == 45 }
    }

    /// `(?=.{3,127}\Z)[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*`
    static func isMediaType(_ text: String) -> Bool {
        let parts = text.split(separator: "/", omittingEmptySubsequences: false)
        guard (3...127).contains(text.utf8.count), parts.count == 2 else { return false }
        let rest: Set<UInt8> = Set("!#$&^_.+-".utf8)
        return parts.allSatisfy { part in
            guard let first = part.utf8.first, isLower(first) || isDigit(first) else { return false }
            return all(part.utf8.dropFirst()) { isLower($0) || isDigit($0) || rest.contains($0) }
        }
    }

    /// `[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}`
    static func isLocator(_ text: String) -> Bool {
        let bytes = Array(text.utf8)
        guard let first = bytes.first, isLower(first) else { return false }
        func tail(_ byte: UInt8) -> Bool { isLower(byte) || isDigit(byte) || (65...90).contains(byte) || byte == 95 || byte == 45 }
        for split in 1..<min(bytes.count, 33) where bytes[split] == 95 {
            let head = bytes[1..<split]
            let rest = bytes[(split + 1)...]
            if head.allSatisfy({ isLower($0) || isDigit($0) || $0 == 95 }), (16...128).contains(rest.count),
                rest.allSatisfy(tail)
            {
                return true
            }
        }
        return false
    }

    /// Python `str.isspace()` characters, so blank claim text matches `str.strip()`.
    private static let pythonWhitespace: Set<UInt32> = [
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
        0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
    ]

    static func isBlank(_ text: String) -> Bool { text.unicodeScalars.allSatisfy { pythonWhitespace.contains($0.value) } }
}

/// Strict JSON value with Python `json` semantics: integers of any size stay
/// integers, fractions and exponents are refused, and duplicate keys fail.
private indirect enum GroundedJSON: Equatable, Encodable {
    case object([String: GroundedJSON])
    case array([GroundedJSON])
    case string(String)
    case integer(Int64)
    /// An integer outside Int64; it fails every range check, as in Python.
    case largeInteger
    case boolean(Bool)
    case null

    func int(in range: ClosedRange<Int64>) -> Int? {
        guard case .integer(let value) = self, range.contains(value) else { return nil }
        return Int(exactly: value)
    }

    /// Python `_require_keys`: unknown, then missing, then `null` members.
    static func requireKeys(_ payload: [String: GroundedJSON], required: Set<String>, optional: Set<String> = []) throws {
        let known = required.union(optional)
        guard payload.keys.allSatisfy(known.contains) else { throw OpenMedGroundedGenerationError.fieldUnknown }
        guard required.isSubset(of: Set(payload.keys)) else { throw OpenMedGroundedGenerationError.fieldMissing }
        guard !known.contains(where: { payload[$0] == .null }) else { throw OpenMedGroundedGenerationError.fieldNull }
    }

    static func parse(_ data: Data, maximumDepth: Int) throws -> GroundedJSON {
        guard String(data: data, encoding: .utf8) != nil else { throw OpenMedGroundedGenerationError.recordInvalid }
        var parser = GroundedJSONParser(bytes: Array(data), maximumDepth: maximumDepth)
        let value = try parser.value(depth: 0)
        parser.skipWhitespace()
        guard parser.position == parser.bytes.count else { throw OpenMedGroundedGenerationError.recordInvalid }
        return value
    }

    /// RFC 8785: members sorted by UTF-16 code units, no insignificant whitespace.
    func canonical() -> String {
        switch self {
        case .object(let members):
            let keys = members.keys.sorted { $0.utf16.lexicographicallyPrecedes($1.utf16) }
            return "{" + keys.map { GroundedJSON.string($0).canonical() + ":" + members[$0]!.canonical() }.joined(separator: ",") + "}"
        case .array(let items): return "[" + items.map { $0.canonical() }.joined(separator: ",") + "]"
        case .integer(let value): return String(value)
        case .largeInteger: return "0"
        case .boolean(let value): return value ? "true" : "false"
        case .null: return "null"
        case .string(let value):
            var result = "\""
            for scalar in value.unicodeScalars {
                switch scalar.value {
                case 0x22: result += "\\\""
                case 0x5C: result += "\\\\"
                case 0x08: result += "\\b"
                case 0x09: result += "\\t"
                case 0x0A: result += "\\n"
                case 0x0C: result += "\\f"
                case 0x0D: result += "\\r"
                case 0..<0x20: result += String(format: "\\u%04x", scalar.value)
                default: result.unicodeScalars.append(scalar)
                }
            }
            return result + "\""
        }
    }

    private struct Key: CodingKey {
        let stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    func encode(to encoder: Encoder) throws {
        switch self {
        case .object(let members):
            var container = encoder.container(keyedBy: Key.self)
            for (key, value) in members { try container.encode(value, forKey: Key(stringValue: key)) }
        case .array(let items):
            var container = encoder.unkeyedContainer()
            for item in items { try container.encode(item) }
        case .string(let value):
            var container = encoder.singleValueContainer()
            try container.encode(value)
        case .integer(let value):
            var container = encoder.singleValueContainer()
            try container.encode(value)
        case .largeInteger:
            var container = encoder.singleValueContainer()
            try container.encode(0)
        case .boolean(let value):
            var container = encoder.singleValueContainer()
            try container.encode(value)
        case .null:
            var container = encoder.singleValueContainer()
            try container.encodeNil()
        }
    }
}

private struct GroundedJSONParser {
    /// Python's default limit on the digits of an integer it converts from text.
    private static let maximumIntegerDigits = 4_300

    let bytes: [UInt8]
    let maximumDepth: Int
    var position = 0

    init(bytes: [UInt8], maximumDepth: Int) {
        self.bytes = bytes
        self.maximumDepth = maximumDepth
    }

    mutating func skipWhitespace() {
        while position < bytes.count, [9, 10, 13, 32].contains(bytes[position]) { position += 1 }
    }

    mutating func value(depth: Int) throws -> GroundedJSON {
        skipWhitespace()
        guard depth <= maximumDepth, position < bytes.count else { throw OpenMedGroundedGenerationError.recordInvalid }
        switch bytes[position] {
        case 0x7B:
            position += 1
            var members: [String: GroundedJSON] = [:]
            skipWhitespace()
            if consume(0x7D) { return .object(members) }
            while true {
                skipWhitespace()
                let key = try string()
                guard members[key] == nil else { throw OpenMedGroundedGenerationError.recordInvalid }
                skipWhitespace()
                guard consume(0x3A) else { throw OpenMedGroundedGenerationError.recordInvalid }
                members[key] = try value(depth: depth + 1)
                skipWhitespace()
                if consume(0x7D) { return .object(members) }
                guard consume(0x2C) else { throw OpenMedGroundedGenerationError.recordInvalid }
            }
        case 0x5B:
            position += 1
            var items: [GroundedJSON] = []
            skipWhitespace()
            if consume(0x5D) { return .array(items) }
            while true {
                items.append(try value(depth: depth + 1))
                skipWhitespace()
                if consume(0x5D) { return .array(items) }
                guard consume(0x2C) else { throw OpenMedGroundedGenerationError.recordInvalid }
            }
        case 0x22: return .string(try string())
        case 0x74:
            try literal("true")
            return .boolean(true)
        case 0x66:
            try literal("false")
            return .boolean(false)
        case 0x6E:
            try literal("null")
            return .null
        case 0x2D, 0x30...0x39: return try integer()
        default: throw OpenMedGroundedGenerationError.recordInvalid
        }
    }

    private mutating func consume(_ byte: UInt8) -> Bool {
        guard position < bytes.count, bytes[position] == byte else { return false }
        position += 1
        return true
    }

    private mutating func literal(_ text: String) throws {
        for byte in text.utf8 {
            guard consume(byte) else { throw OpenMedGroundedGenerationError.recordInvalid }
        }
    }

    private mutating func integer() throws -> GroundedJSON {
        let start = position
        _ = consume(0x2D)
        let digitsStart = position
        if !consume(0x30) {
            guard position < bytes.count, (0x31...0x39).contains(bytes[position]) else {
                throw OpenMedGroundedGenerationError.recordInvalid
            }
            while position < bytes.count, (0x30...0x39).contains(bytes[position]) { position += 1 }
        }
        // Python parses fractions and exponents as floats, which the envelope refuses.
        if position < bytes.count, [0x2E, 0x45, 0x65].contains(bytes[position]) {
            throw OpenMedGroundedGenerationError.recordInvalid
        }
        guard position - digitsStart <= Self.maximumIntegerDigits else { throw OpenMedGroundedGenerationError.recordInvalid }
        guard let value = Int64(String(decoding: bytes[start..<position], as: UTF8.self)) else { return .largeInteger }
        return .integer(value)
    }

    private mutating func hex4() throws -> UInt32 {
        guard position + 4 <= bytes.count else { throw OpenMedGroundedGenerationError.recordInvalid }
        var value: UInt32 = 0
        for byte in bytes[position..<(position + 4)] {
            let digit: UInt8
            switch byte {
            case 0x30...0x39: digit = byte - 0x30
            case 0x41...0x46: digit = byte - 0x37
            case 0x61...0x66: digit = byte - 0x57
            default: throw OpenMedGroundedGenerationError.recordInvalid
            }
            value = value << 4 | UInt32(digit)
        }
        position += 4
        return value
    }

    /// Strict JSON string; a lone surrogate escape becomes U+FFFD, which every
    /// envelope grammar then refuses as Python refuses the lone surrogate.
    private mutating func string() throws -> String {
        guard consume(0x22) else { throw OpenMedGroundedGenerationError.recordInvalid }
        var raw: [UInt8] = []
        while position < bytes.count {
            let byte = bytes[position]
            position += 1
            switch byte {
            case 0x22: return String(decoding: raw, as: UTF8.self)
            case 0x5C:
                guard position < bytes.count else { throw OpenMedGroundedGenerationError.recordInvalid }
                let escape = bytes[position]
                position += 1
                switch escape {
                case 0x22, 0x5C, 0x2F: raw.append(escape)
                case 0x62: raw.append(0x08)
                case 0x66: raw.append(0x0C)
                case 0x6E: raw.append(0x0A)
                case 0x72: raw.append(0x0D)
                case 0x74: raw.append(0x09)
                case 0x75:
                    var code = try hex4()
                    if (0xD800...0xDBFF).contains(code), position + 6 <= bytes.count, bytes[position] == 0x5C, bytes[position + 1] == 0x75 {
                        let saved = position
                        position += 2
                        let low = try hex4()
                        if (0xDC00...0xDFFF).contains(low) {
                            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        } else {
                            position = saved
                        }
                    }
                    let scalar = Unicode.Scalar(code) ?? "\u{FFFD}"
                    raw.append(contentsOf: Array(String(scalar).utf8))
                default: throw OpenMedGroundedGenerationError.recordInvalid
                }
            case 0..<0x20: throw OpenMedGroundedGenerationError.recordInvalid
            default: raw.append(byte)
            }
        }
        throw OpenMedGroundedGenerationError.recordInvalid
    }
}
