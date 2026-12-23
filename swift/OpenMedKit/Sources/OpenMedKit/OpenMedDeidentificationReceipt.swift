import CryptoKit
import Foundation

/// How OpenMedKit builds the receipt of each de-identification result.
///
/// Without a key (``unsigned``) every result still carries a receipt, with
/// `"signature": null` and no content digests. With a key, the receipt also
/// records keyed `input_text` and `output_text` digests and is signed with
/// HMAC-SHA256, so it verifies with ``OpenMedReceiptVerifier`` and with
/// Python's `verify_policy_receipt`. OpenMedKit ships no key; the caller keeps
/// custody of it.
///
/// Model and bundle details come from the caller, for example from the model
/// catalog, and are stored value-free: a hub-style model id becomes a
/// lowercase label (`org/name` becomes `org:name`), and a path-like or
/// malformed id becomes `local`. A malformed model format or revision is
/// dropped. Nothing here reads a clock: `issuedAt` is caller-supplied.
public struct OpenMedReceiptOptions: Sendable, CustomStringConvertible {
    /// The key id recorded when the caller names none.
    public static let defaultKeyID = "default"
    /// Unsigned receipts with no model details.
    public static let unsigned = OpenMedReceiptOptions(
        key: nil, keyID: defaultKeyID, modelLabel: nil, modelFormat: nil, modelRevision: nil,
        modelDigest: nil, bundleDigest: nil, issuedAt: nil)

    let key: SymmetricKey?
    /// Non-secret identifier recorded next to the signature.
    public let keyID: String
    /// The value-free `model.id` label, or `nil`.
    public let modelLabel: String?
    /// The `model.format` label, or `nil`.
    public let modelFormat: String?
    /// The `model.revision` label, or `nil`.
    public let modelRevision: String?
    /// The `model` artifact digest, or `nil`.
    public let modelDigest: String?
    /// The `bundle` artifact digest, or `nil`.
    public let bundleDigest: String?
    /// The `issued_at` time, or `nil`.
    public let issuedAt: String?

    /// Whether receipts are signed.
    public var isSigning: Bool { key != nil }

    /// Creates receipt options.
    ///
    /// - Parameters:
    ///   - key: Receipt signing key, or `nil` for unsigned receipts.
    ///   - keyID: Non-secret key identifier (default `default`).
    ///   - modelID: Model identifier; stored only as a value-free label.
    ///   - modelFormat: Model format label such as `mlx` or `coreml`.
    ///   - modelRevision: Model commit, 7 to 64 lowercase hex digits.
    ///   - modelDigest: `sha256:` digest of the model artifact.
    ///   - bundleDigest: `sha256:` digest of the model bundle.
    ///   - issuedAt: `YYYY-MM-DDTHH:MM:SSZ` issue time.
    /// - Throws: ``OpenMedPolicyReceiptError`` `signing_key_missing` for an
    ///   empty key, `key_id_invalid`, `digest_invalid` or `timestamp_invalid`.
    public init(
        key: SymmetricKey? = nil,
        keyID: String = defaultKeyID,
        modelID: String? = nil,
        modelFormat: String? = nil,
        modelRevision: String? = nil,
        modelDigest: String? = nil,
        bundleDigest: String? = nil,
        issuedAt: String? = nil
    ) throws {
        if let key, key.bitCount == 0 { throw OpenMedPolicyReceiptError(.signingKeyMissing) }
        try OpenMedPolicyReceipt.require(.keyID, keyID, .signatureKeyID, .keyIDInvalid)
        for digest in [modelDigest, bundleDigest].compactMap({ $0 }) {
            try OpenMedPolicyReceipt.require(.digest, digest, .digests, .digestInvalid)
        }
        if let issuedAt { try OpenMedPolicyReceipt.require(.timestamp, issuedAt, .issuedAt, .timestampInvalid) }
        self.init(
            key: key,
            keyID: keyID,
            modelLabel: Self.modelLabel(modelID),
            modelFormat: modelFormat.flatMap { OpenMedContractGrammar.label.matches($0) ? $0 : nil },
            modelRevision: modelRevision.flatMap { OpenMedContractGrammar.revision.matches($0) ? $0 : nil },
            modelDigest: modelDigest,
            bundleDigest: bundleDigest,
            issuedAt: issuedAt
        )
    }

    private init(
        key: SymmetricKey?,
        keyID: String,
        modelLabel: String?,
        modelFormat: String?,
        modelRevision: String?,
        modelDigest: String?,
        bundleDigest: String?,
        issuedAt: String?
    ) {
        self.key = key
        self.keyID = keyID
        self.modelLabel = modelLabel
        self.modelFormat = modelFormat
        self.modelRevision = modelRevision
        self.modelDigest = modelDigest
        self.bundleDigest = bundleDigest
        self.issuedAt = issuedAt
    }

    /// The value-free `model.id` label for a model identifier.
    static func modelLabel(_ modelID: String?) -> String? {
        guard let modelID, !modelID.isEmpty else { return nil }
        guard OpenMedContractGrammar.hubModelID.matches(modelID), !modelID.contains("..") else { return "local" }
        let label = modelID.lowercased().replacingOccurrences(of: "/", with: ":")
        return OpenMedContractGrammar.label.matches(label) ? label : "local"
    }

    /// Signing state and key id only; never the key or model details.
    public var description: String {
        "OpenMedReceiptOptions(\(isSigning ? "signed" : "unsigned"), keyID: \(keyID))"
    }
}

extension OpenMedPolicyReceipt {
    /// `deidentification`: the receipt type of de-identification results.
    public static let deidentificationReceiptType = "deidentification"
    /// The schema identifier de-identification receipts name as their source.
    public static let deidentificationSourceSchema = "openmed.deidentification_result.v1"
    static let completedDecision = "completed"
    static let contentDigestContext = Data("openmed.policy_receipt.content_digest.v1".utf8)

    /// Builds the receipt of one de-identification result.
    ///
    /// The profile is pinned by `tests/fixtures/parity/deidentification_receipt_v1.json`:
    /// counts by portable canonical label (`entities.unmapped` for any other
    /// label) and by action (`actions.other` for a non-token action),
    /// `mapping_returned = false`, the method label for method results, model
    /// details and artifact digests from `options`, and keyed content digests
    /// only when `options` has a key. No text, replacement or identifier is
    /// stored.
    static func deidentification(
        originalText: String,
        deidentifiedText: String,
        spans: [(canonicalLabel: String, action: String)],
        method: String?,
        policy: OpenMedReceiptPolicy?,
        options: OpenMedReceiptOptions
    ) -> OpenMedPolicyReceipt {
        let taxonomy = Set(Policy.bundledTaxonomy?.labels ?? [])
        var counts = ["entities": spans.count]
        for span in spans {
            let label = taxonomy.contains(span.canonicalLabel) && isKeySegment(span.canonicalLabel) ? span.canonicalLabel : "unmapped"
            counts["entities." + label, default: 0] += 1
            let action = OpenMedContractGrammar.token.matches(span.action) ? span.action : "other"
            counts["actions." + action, default: 0] += 1
        }
        var labels: [String: String] = [:]
        if let method, OpenMedContractGrammar.label.matches(method) { labels["method"] = method }
        if let model = options.modelLabel { labels["model.id"] = model }
        if let format = options.modelFormat { labels["model.format"] = format }
        if let revision = options.modelRevision { labels["model.revision"] = revision }
        var digests: [String: String] = [:]
        if let model = options.modelDigest { digests["model"] = model }
        if let bundle = options.bundleDigest { digests["bundle"] = bundle }
        if let key = options.key {
            digests["input_text"] = contentDigest(key: key, name: "input_text", content: originalText)
            digests["output_text"] = contentDigest(key: key, name: "output_text", content: deidentifiedText)
        }
        let receipt = OpenMedPolicyReceipt(
            unchecked: deidentificationReceiptType,
            decision: completedDecision,
            sourceSchema: deidentificationSourceSchema,
            policy: policy,
            reasonCodes: [],
            counts: counts,
            countBands: [:],
            digests: digests,
            labels: labels,
            flags: ["mapping_returned": false],
            evidence: [],
            issuedAt: options.issuedAt,
            signature: nil
        )
        guard let key = options.key else { return receipt }
        return receipt.signedUnchecked(with: key, keyID: options.keyID)
    }

    /// Whether `label` is one dotted segment of a receipt key (`[A-Za-z0-9_]{1,64}`).
    private static func isKeySegment(_ label: String) -> Bool {
        (1...64).contains(label.unicodeScalars.count)
            && label.unicodeScalars.allSatisfy { $0.isASCII && ($0 == "_" || CharacterSet.alphanumerics.contains($0)) }
    }

    /// The receipt `policy` member for a portable policy profile: its name,
    /// document schema version and digest.
    static func receiptPolicy(for policy: Policy) -> OpenMedReceiptPolicy {
        receiptPolicy(name: policy.name, version: String(policy.schemaVersion), digest: policy.digest)
    }

    /// A receipt `policy` member from loose parts; malformed parts are dropped,
    /// and a malformed name becomes `custom`.
    static func receiptPolicy(name: String, version: String?, digest: String?) -> OpenMedReceiptPolicy {
        OpenMedReceiptPolicy(
            unchecked: OpenMedContractGrammar.schemaID.matches(name) ? name : "custom",
            version: version.flatMap { OpenMedContractGrammar.version.matches($0) ? $0 : nil },
            digest: digest.flatMap { OpenMedContractGrammar.digest.matches($0) ? $0 : nil }
        )
    }

    /// The keyed digest a signed receipt records for `content`: HMAC-SHA256 of
    /// the UTF-8 text under `HMAC-SHA256(key, context + 0x00 + name)`, as
    /// Python's `receipt_content_digest`.
    static func contentDigest(key: SymmetricKey, name: String, content: String) -> String {
        let derived = HMAC<SHA256>.authenticationCode(
            for: contentDigestContext + Data([0]) + Data(name.utf8), using: key)
        let mac = HMAC<SHA256>.authenticationCode(for: Data(content.utf8), using: SymmetricKey(data: Data(derived)))
        return "hmac-sha256:" + mac.map { String(format: "%02x", $0) }.joined()
    }
}
