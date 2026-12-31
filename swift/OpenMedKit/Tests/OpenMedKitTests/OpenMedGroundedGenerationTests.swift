import CryptoKit
import Foundation
import XCTest

@testable import OpenMedKit

/// Replays `tests/fixtures/parity/grounded_generation_v1.json`, generated from
/// Python `openmed.clinical.grounded_generation`, through
/// ``OpenMedGroundedGeneration``.
///
/// Valid envelopes must parse, expose the recorded fields and re-encode the
/// recorded canonical JSON byte for byte; invalid envelopes must fail with the
/// recorded Python reason code; text spans must resolve to the recorded
/// Unicode scalar, UTF-16 and UTF-8 offsets. Every value is synthetic.
final class OpenMedGroundedGenerationTests: ContractGateTestCase {
    private static let fixtureID = "grounded_generation_v1"
    private static let vectorsPath = "tests/fixtures/parity/grounded_generation_v1.json"
    private static let sentinel = "OMKSENTINEL7Q4Z grounded claim"

    private static func repositoryRoot() -> URL {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        return root
    }

    private func vectors() throws -> [String: Any] {
        let data = try ContractGateReporter.read(Self.repositoryRoot().appending(path: Self.vectorsPath))
        let vectors = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(vectors["schema"] as? String, "openmed.grounded_generation_vectors")
        XCTAssertEqual(vectors["version"] as? Int, 1)
        XCTAssertEqual(vectors["synthetic_only"] as? Bool, true)
        XCTAssertEqual(vectors["offset_unit"] as? String, "unicode_scalar")
        return vectors
    }

    private func group(_ key: String) throws -> [[String: Any]] {
        try XCTUnwrap(vectors()[key] as? [[String: Any]])
    }

    private static func envelope(_ item: [String: Any], key: String = "input_json") throws -> OpenMedGroundedGeneration {
        try OpenMedGroundedGeneration(json: XCTUnwrap(item[key] as? String))
    }

    private static func utf8Offset(_ scalars: [Unicode.Scalar], _ offset: Int) -> Int {
        scalars[..<offset].reduce(0) { $0 + UTF8.width($1) }
    }

    // MARK: - Vocabularies

    func testVocabulariesMatchThePythonReference() throws {
        let vectors = try vectors()
        let pythonCodes = Set(try XCTUnwrap(vectors["error_codes"] as? [String]))
        let kitCodes = Set(OpenMedGroundedGenerationError.allCases.map(\.rawValue))
        XCTAssertTrue(kitCodes.isSubset(of: pythonCodes), "every kit code is a Python reason code")
        let parseCodes = Set(try group("invalid").compactMap { $0["code"] as? String })
        XCTAssertTrue(parseCodes.isSubset(of: kitCodes), "every parse code has a kit case")
        XCTAssertEqual(
            vectors["withheld_reasons"] as? [String], OpenMedGroundedGeneration.WithheldReason.allCases.map(\.rawValue))
        XCTAssertEqual(vectors["support_states"] as? [String], OpenMedGroundedClaim.Support.allCases.map(\.rawValue))
        XCTAssertEqual(
            vectors["verification_modes"] as? [String], OpenMedGroundedGeneration.Verification.allCases.map(\.rawValue))
        XCTAssertEqual(vectors["envelope_schema_version"] as? Int, OpenMedGroundedGeneration.schemaVersion)
        let limits = try XCTUnwrap(vectors["limits"] as? [String: Int])
        XCTAssertEqual(limits["max_claims"], OpenMedGroundedGeneration.maximumClaims)
        XCTAssertEqual(limits["max_evidence_per_claim"], OpenMedGroundedGeneration.maximumEvidencePerClaim)
        XCTAssertEqual(limits["max_safe_integer"], 9_007_199_254_740_991)
    }

    // MARK: - Valid envelopes

    func testEveryValidVectorParsesAndReencodesTheCanonicalJSON() throws {
        let cases = try group("valid")
        XCTAssertGreaterThanOrEqual(cases.count, 10)
        for item in cases {
            let id = try XCTUnwrap(item["id"] as? String)
            try contractCase("valid/\(id)", of: Self.fixtureID) {
                let envelope = try Self.envelope(item)
                let canonical = try XCTUnwrap(item["canonical_json"] as? String)
                XCTAssertEqual(String(decoding: envelope.canonicalJSON(), as: UTF8.self), canonical, id)
                XCTAssertEqual(envelope.envelopeDigest, item["envelope_digest"] as? String, id)
                XCTAssertEqual(try Self.envelope(item, key: "canonical_json"), envelope, id)

                let expected = try XCTUnwrap(item["expected"] as? [String: Any])
                XCTAssertEqual(envelope.capability, expected["capability"] as? String, id)
                XCTAssertEqual(envelope.regulatoryTier.rawValue, expected["regulatory_tier"] as? String, id)
                XCTAssertEqual(envelope.verification.rawValue, expected["verification"] as? String, id)
                XCTAssertEqual(envelope.notice.id, expected["notice_id"] as? String, id)
                XCTAssertEqual(envelope.source.kind.rawValue, expected["source_kind"] as? String, id)
                XCTAssertEqual(envelope.source.length, expected["source_length"] as? Int, id)
                XCTAssertEqual(envelope.released, expected["released"] as? Bool, id)
                XCTAssertEqual(envelope.withheldTotal, expected["withheld_total"] as? Int, id)
                XCTAssertTrue(envelope.reviewRequired)
                let withheld = try XCTUnwrap(expected["withheld"] as? [String: Int])
                XCTAssertEqual(Dictionary(uniqueKeysWithValues: envelope.withheld.map { ($0.key.rawValue, $0.value) }), withheld, id)
                if let abstention = expected["abstention"] as? [String: Any] {
                    XCTAssertEqual(envelope.abstention?.stage.rawValue, abstention["stage"] as? String, id)
                    XCTAssertEqual(envelope.abstention?.reason.rawValue, abstention["reason"] as? String, id)
                    XCTAssertEqual(envelope.abstention?.schemaVersion, abstention["schema_version"] as? Int, id)
                } else {
                    XCTAssertNil(envelope.abstention, id)
                }
                let claims = try XCTUnwrap(expected["claims"] as? [[String: Any]])
                XCTAssertEqual(envelope.claims.count, expected["claim_count"] as? Int, id)
                XCTAssertEqual(envelope.claims.count, claims.count, id)
                for (claim, row) in zip(envelope.claims, claims) {
                    XCTAssertNil(claim.text, id)
                    XCTAssertEqual(claim.claimDigest, row["claim_digest"] as? String, id)
                    XCTAssertEqual(claim.support.rawValue, row["support"] as? String, id)
                    XCTAssertEqual(claim.claimClass, row["claim_class"] as? String, id)
                    let evidence = try XCTUnwrap(row["evidence"] as? [[String: Any]])
                    XCTAssertEqual(claim.evidence.count, evidence.count, id)
                    for (reference, ref) in zip(claim.evidence, evidence) {
                        XCTAssertEqual(reference.kind.rawValue, ref["kind"] as? String, id)
                        if let box = ref["box"] as? [Int] {
                            XCTAssertEqual(reference.box.map { [$0.x0, $0.y0, $0.x1, $0.y1] }, box, id)
                            XCTAssertNil(reference.start, id)
                        } else {
                            XCTAssertEqual(reference.start, ref["start"] as? Int, id)
                            XCTAssertEqual(reference.end, ref["end"] as? Int, id)
                            XCTAssertNil(reference.box, id)
                        }
                    }
                }
            }
        }
    }

    func testRecordedOffsetsResolveInTheSyntheticSource() throws {
        for item in try group("valid") {
            guard let text = item["source_text"] as? String else { continue }
            let id = try XCTUnwrap(item["id"] as? String)
            try contractCase("valid/\(id)", of: Self.fixtureID) {
                let envelope = try Self.envelope(item)
                XCTAssertEqual(OpenMedGroundingSource.text(text), envelope.source, id)
                let scalars = Array(text.unicodeScalars)
                let expected = try XCTUnwrap((item["expected"] as? [String: Any])?["claims"] as? [[String: Any]])
                for (claim, row) in zip(envelope.claims, expected) {
                    let rows = try XCTUnwrap(row["evidence"] as? [[String: Any]])
                    for (reference, ref) in zip(claim.evidence, rows) {
                        XCTAssertEqual(try reference.coveredText(in: text), ref["text"] as? String, id)
                        let utf16 = try reference.utf16Range(in: text)
                        XCTAssertEqual(utf16.lowerBound, ref["utf16_start"] as? Int, id)
                        XCTAssertEqual(utf16.upperBound, ref["utf16_end"] as? Int, id)
                        XCTAssertEqual(Self.utf8Offset(scalars, try XCTUnwrap(reference.start)), ref["utf8_start"] as? Int, id)
                        XCTAssertEqual(Self.utf8Offset(scalars, try XCTUnwrap(reference.end)), ref["utf8_end"] as? Int, id)
                        let nsRange = NSRange(location: utf16.lowerBound, length: utf16.count)
                        XCTAssertEqual((text as NSString).substring(with: nsRange), ref["text"] as? String, id)
                    }
                }
            }
        }
    }

    func testBuildBlocksRebuildTheSameEnvelopeOnDevice() throws {
        var built = 0
        for item in try group("valid") {
            guard let build = item["build"] as? [String: Any] else { continue }
            let id = try XCTUnwrap(item["id"] as? String)
            try contractCase("valid/\(id)", of: Self.fixtureID) {
                let envelope = try Self.build(build)
                let canonical = try XCTUnwrap(item["canonical_json"] as? String)
                let rendered = String(decoding: envelope.canonicalJSON(), as: UTF8.self)
                XCTAssertEqual(rendered, canonical, id)
                XCTAssertEqual(envelope, try Self.envelope(item).withClaimText(from: envelope), id)
                let texts = try XCTUnwrap(build["claims"] as? [[String: Any]]).compactMap { $0["text"] as? String }
                XCTAssertEqual(envelope.claims.map(\.text), texts, id)
                for (claim, text) in zip(envelope.claims, texts) {
                    XCTAssertFalse(rendered.contains(text), id)
                    XCTAssertFalse(claim.description.contains(text), id)
                    XCTAssertFalse(envelope.description.contains(text), id)
                }
                built += 1
            }
        }
        XCTAssertGreaterThanOrEqual(built, 8)
    }

    private static func build(_ spec: [String: Any]) throws -> OpenMedGroundedGeneration {
        let sourceSpec = try XCTUnwrap(spec["source"] as? [String: Any])
        let text = sourceSpec["text"] as? String
        let source: OpenMedGroundingSource
        if let text {
            source = .text(text)
        } else {
            source = try .image(
                digest: XCTUnwrap(sourceSpec["digest"] as? String), width: XCTUnwrap(sourceSpec["width"] as? Int),
                height: XCTUnwrap(sourceSpec["height"] as? Int), mediaType: XCTUnwrap(sourceSpec["media_type"] as? String))
        }
        let claims = try XCTUnwrap(spec["claims"] as? [[String: Any]]).map { row in
            let evidence: [OpenMedGroundedEvidence]
            if let text {
                evidence = try XCTUnwrap(row["spans"] as? [[Int]]).map {
                    try .textSpan(in: text, start: $0[0], end: $0[1], source: source)
                }
            } else {
                evidence = try XCTUnwrap(row["boxes"] as? [[Int]]).map {
                    try .imageRegion(of: source, box: OpenMedGroundedBox(x0: $0[0], y0: $0[1], x1: $0[2], y1: $0[3]))
                }
            }
            return try OpenMedGroundedClaim(
                text: XCTUnwrap(row["text"] as? String), evidence: evidence,
                support: XCTUnwrap(OpenMedGroundedClaim.Support(rawValue: XCTUnwrap(row["support"] as? String))),
                claimClass: row["claim_class"] as? String)
        }
        var withheld: [OpenMedGroundedGeneration.WithheldReason: Int] = [:]
        for (reason, count) in try XCTUnwrap(spec["withheld"] as? [String: Int]) {
            withheld[try XCTUnwrap(OpenMedGroundedGeneration.WithheldReason(rawValue: reason))] = count
        }
        var abstention: MultimodalAbstentionRecord?
        if let row = spec["abstention"] as? [String: String] {
            abstention = try MultimodalAbstentionRecord(
                stage: XCTUnwrap(MultimodalAbstentionStage(rawValue: XCTUnwrap(row["stage"]))),
                reason: XCTUnwrap(MultimodalAbstentionReason(rawValue: XCTUnwrap(row["reason"]))))
        }
        let notice = try (spec["notice_id"] as? String).map { try XCTUnwrap(OpenMedDisclaimer.notice(id: $0)) }
        return try OpenMedGroundedGeneration(
            capability: XCTUnwrap(spec["capability"] as? String),
            regulatoryTier: XCTUnwrap(OpenMedRegulatoryTier(rawValue: XCTUnwrap(spec["regulatory_tier"] as? String))),
            source: source, claims: claims, withheld: withheld, abstention: abstention,
            verification: XCTUnwrap(OpenMedGroundedGeneration.Verification(rawValue: XCTUnwrap(spec["verification"] as? String))),
            notice: notice)
    }

    // MARK: - Invalid envelopes

    func testEveryInvalidVectorFailsWithTheRecordedPythonCode() throws {
        let cases = try group("invalid")
        XCTAssertGreaterThanOrEqual(cases.count, 60)
        for item in cases {
            let id = try XCTUnwrap(item["id"] as? String)
            let code = try XCTUnwrap(item["code"] as? String)
            try contractCase("invalid/\(id)", of: Self.fixtureID) {
                XCTAssertThrowsError(try Self.envelope(item), id) { error in
                    XCTAssertEqual((error as? OpenMedGroundedGenerationError)?.rawValue, code, id)
                }
            }
        }
    }

    func testOffsetsBeyondTheDeclaredSourceLengthAreRejected() throws {
        let item = try XCTUnwrap(try group("valid").first { $0["id"] as? String == "text-two-claims-unverified" })
        let envelope = try Self.envelope(item)
        let length = try XCTUnwrap(envelope.source.length)
        let canonical = try XCTUnwrap(item["canonical_json"] as? String)
        let end = try XCTUnwrap(envelope.claims[0].evidence[0].end)
        func replacingEnd(_ value: Int) -> String {
            canonical.replacingOccurrences(of: "\"location\":{\"end\":\(end),", with: "\"location\":{\"end\":\(value),")
        }
        XCTAssertNoThrow(try OpenMedGroundedGeneration(json: replacingEnd(length)))
        for value in [length + 1, length + 1_000, 9_007_199_254_740_991] {
            XCTAssertThrowsError(try OpenMedGroundedGeneration(json: replacingEnd(value))) { error in
                XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceOutOfBounds)
            }
        }
    }

    // MARK: - Text-span builds

    func testSpanBuildsMatchTheRecordedReferences() throws {
        let cases = try group("span_builds")
        XCTAssertGreaterThanOrEqual(cases.count, 10)
        for item in cases {
            let id = try XCTUnwrap(item["id"] as? String)
            let text = try XCTUnwrap(item["source_text"] as? String)
            let start = try XCTUnwrap(item["start"] as? Int)
            let end = try XCTUnwrap(item["end"] as? Int)
            try contractCase("span_builds/\(id)", of: Self.fixtureID) {
                if let code = item["code"] as? String {
                    XCTAssertThrowsError(try OpenMedGroundedEvidence.textSpan(in: text, start: start, end: end), id) { error in
                        XCTAssertEqual((error as? OpenMedGroundedGenerationError)?.rawValue, code, id)
                    }
                    return
                }
                let expected = try XCTUnwrap(item["expected"] as? [String: Any])
                let evidence = try OpenMedGroundedEvidence.textSpan(in: text, start: start, end: end)
                XCTAssertEqual(evidence.digest, expected["digest"] as? String, id)
                XCTAssertEqual(evidence.locator, expected["locator"] as? String, id)
                XCTAssertEqual(OpenMedGroundingSource.text(text).digest, expected["source_digest"] as? String, id)
                XCTAssertEqual(OpenMedGroundingSource.text(text).length, expected["source_length"] as? Int, id)
                XCTAssertEqual(try evidence.coveredText(in: text), expected["text"] as? String, id)
                let utf16 = try evidence.utf16Range(in: text)
                XCTAssertEqual(utf16, try XCTUnwrap(expected["utf16_start"] as? Int)..<XCTUnwrap(expected["utf16_end"] as? Int), id)
                let scalars = Array(text.unicodeScalars)
                XCTAssertEqual(Self.utf8Offset(scalars, start), expected["utf8_start"] as? Int, id)
                XCTAssertEqual(Self.utf8Offset(scalars, end), expected["utf8_end"] as? Int, id)
                let claim = try OpenMedGroundedClaim(text: "Synthetic claim.", evidence: [evidence])
                let envelope = try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: .text(text), claims: [claim])
                let rendered = String(decoding: envelope.canonicalJSON(), as: UTF8.self)
                XCTAssertTrue(rendered.contains("\"ref\":" + (try XCTUnwrap(expected["ref_json"] as? String))), id)
            }
        }
    }

    func testOffsetHelpersRefuseUTF16LengthsAndForeignSources() throws {
        let text = "\u{1F642}\u{1F642}"
        XCTAssertEqual(text.utf16.count, 4)
        XCTAssertThrowsError(try OpenMedGroundedEvidence.textSpan(in: text, start: 0, end: 3)) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceOutOfBounds)
        }
        let evidence = try OpenMedGroundedEvidence.textSpan(in: text, start: 1, end: 2)
        XCTAssertEqual(try evidence.utf16Range(in: text), 2..<4)
        XCTAssertEqual(try evidence.coveredText(in: text), "\u{1F642}")
        XCTAssertThrowsError(try evidence.coveredText(in: "\u{1F642}\u{1F643}")) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceMismatch)
        }
        XCTAssertThrowsError(try OpenMedGroundedEvidence.textSpan(in: text, start: 0, end: 1, source: .text("abc"))) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceMismatch)
        }
        let image = try OpenMedGroundingSource.image(digest: String(repeating: "a", count: 64), width: 8, height: 8, mediaType: "image/png")
        XCTAssertEqual(image.digest, "sha256:" + String(repeating: "a", count: 64))
        let region = try OpenMedGroundedEvidence.imageRegion(of: image, box: OpenMedGroundedBox(x0: 0, y0: 0, x1: 8, y1: 8))
        XCTAssertThrowsError(try region.coveredText(in: text)) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceKindMismatch)
        }
        XCTAssertThrowsError(try OpenMedGroundedEvidence.imageRegion(of: image, box: OpenMedGroundedBox(x0: 0, y0: 0, x1: 9, y1: 8))) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceOutOfBounds)
        }
        XCTAssertThrowsError(try OpenMedGroundedEvidence.imageRegion(of: image, box: OpenMedGroundedBox(x0: 4, y0: 0, x1: 4, y1: 8))) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .evidenceInvalid)
        }
        XCTAssertThrowsError(try OpenMedGroundedEvidence.imageRegion(of: .text(text), box: OpenMedGroundedBox(x0: 0, y0: 0, x1: 1, y1: 1))) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .referenceKindMismatch)
        }
    }

    // MARK: - On-device construction

    func testConstructionEnforcesTheEnvelopeInvariants() throws {
        let text = "Synthetic note: denies fever."
        let source = OpenMedGroundingSource.text(text)
        let evidence = try OpenMedGroundedEvidence.textSpan(in: text, start: 16, end: 28)
        let claim = try OpenMedGroundedClaim(text: "Fever is denied.", evidence: [evidence, evidence])
        XCTAssertEqual(claim.evidence.count, 1, "duplicate evidence collapses in order")
        let abstention = try MultimodalAbstentionRecord(stage: .postProcess, reason: .insufficientEvidence)

        func code(_ body: () throws -> Any) -> String? {
            do {
                _ = try body()
                return nil
            } catch {
                return (error as? OpenMedGroundedGenerationError)?.rawValue
            }
        }
        XCTAssertEqual(code { try OpenMedGroundedClaim(text: " \u{3000}\n", evidence: [evidence]) }, "claim_text_invalid")
        XCTAssertEqual(code { try OpenMedGroundedClaim(text: "Fever.", evidence: []) }, "claim_unbound")
        XCTAssertEqual(code { try OpenMedGroundedClaim(text: "Fever.", evidence: [evidence], claimClass: "Bad Class") }, "claim_invalid")
        XCTAssertEqual(
            code { try OpenMedGroundedGeneration(capability: "brief", regulatoryTier: .unknown, source: source, claims: [claim]) },
            "regulatory_tier_invalid")
        XCTAssertEqual(
            code { try OpenMedGroundedGeneration(capability: "Brief!", regulatoryTier: .assistiveReview, source: source, claims: [claim]) },
            "capability_invalid")
        XCTAssertEqual(
            code { try OpenMedGroundedGeneration(capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: []) },
            "abstention_required")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: [claim], abstention: abstention)
            }, "abstention_with_claims")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: [claim], verification: .localNLI)
            }, "support_invalid")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: .text(text + " More."), claims: [claim])
            }, "reference_foreign_source")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: [claim],
                    notice: OpenMedDisclaimer.forTier(.informational))
            }, "notice_invalid")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: [claim], withheld: [.uncited: -1])
            }, "withheld_invalid")
        XCTAssertEqual(
            code {
                try OpenMedGroundedGeneration(
                    capability: "brief", regulatoryTier: .assistiveReview, source: source,
                    claims: Array(repeating: claim, count: OpenMedGroundedGeneration.maximumClaims + 1))
            }, "claim_limit_exceeded")

        let envelope = try OpenMedGroundedGeneration(
            capability: "brief", regulatoryTier: .assistiveReview, source: source, claims: [claim], withheld: [.uncited: 2])
        XCTAssertTrue(envelope.reviewRequired)
        XCTAssertEqual(envelope.notice, try OpenMedDisclaimer.forTier(.assistiveReview))
        XCTAssertEqual(envelope.withheld.count, OpenMedGroundedGeneration.WithheldReason.allCases.count)
        XCTAssertEqual(envelope.withheldTotal, 2)
        let parsed = try OpenMedGroundedGeneration(json: envelope.canonicalJSON())
        XCTAssertEqual(parsed.canonicalJSON(), envelope.canonicalJSON())
        XCTAssertNil(parsed.claims[0].text)
        XCTAssertEqual(parsed.claims[0].claimDigest, claim.claimDigest)
    }

    // MARK: - Privacy

    func testDescriptionsEncodingAndReflectionOmitClaimText() throws {
        let text = "Synthetic note: denies fever."
        let evidence = try OpenMedGroundedEvidence.textSpan(in: text, start: 16, end: 28)
        let claim = try OpenMedGroundedClaim(text: Self.sentinel, evidence: [evidence])
        let envelope = try OpenMedGroundedGeneration(
            capability: "brief", regulatoryTier: .assistiveReview, source: .text(text), claims: [claim])
        XCTAssertEqual(claim.text, Self.sentinel)

        var dumped = ""
        dump(envelope, to: &dumped)
        dump(claim, to: &dumped)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let renderings = [
            claim.description, claim.debugDescription, String(describing: claim), String(reflecting: claim),
            envelope.description, envelope.debugDescription, String(describing: envelope), String(reflecting: envelope),
            dumped, String(decoding: envelope.canonicalJSON(), as: UTF8.self),
            String(decoding: try encoder.encode(envelope), as: UTF8.self),
        ]
        for rendering in renderings {
            XCTAssertFalse(rendering.contains("OMKSENTINEL7Q4Z"))
            XCTAssertFalse(rendering.contains("denies fever"))
        }
        XCTAssertEqual(claim.description, "OpenMedGroundedClaim(evidence: 1, support: unverified)")
        XCTAssertEqual(
            envelope.description, "OpenMedGroundedGeneration(claims: 1, withheld: 0, abstained: false, reviewRequired: true)")
    }

    func testEncodableFormRoundTripsThroughTheStrictParser() throws {
        let item = try XCTUnwrap(try group("valid").first { $0["id"] as? String == "image-region-claim" })
        let envelope = try Self.envelope(item)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted]
        XCTAssertEqual(try OpenMedGroundedGeneration(json: encoder.encode(envelope)), envelope)
    }

    func testDocumentsPastTheKitBoundsAreRefused() throws {
        let oversized = Data(count: OpenMedGroundedGeneration.maximumDocumentBytes + 1)
        XCTAssertThrowsError(try OpenMedGroundedGeneration(json: oversized)) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .recordInvalid)
        }
        let nested = String(repeating: "[", count: 80) + String(repeating: "]", count: 80)
        XCTAssertThrowsError(try OpenMedGroundedGeneration(json: "{\"extra\":\(nested)}")) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .recordInvalid)
        }
        for malformed in ["", "{", "{\"a\":\"\\u+123\"}", "{\"a\":\"\u{1}\"}", "\u{FEFF}{}", "{\"a\":01}", "{\"a\":-}"] {
            XCTAssertThrowsError(try OpenMedGroundedGeneration(json: malformed)) { error in
                XCTAssertEqual(error as? OpenMedGroundedGenerationError, .recordInvalid)
            }
        }
        XCTAssertThrowsError(try OpenMedGroundedGeneration(json: Data([0x7B, 0xFF, 0x7D]))) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .recordInvalid)
        }
        // A well-formed object passes the JSON layer and fails on its members.
        XCTAssertThrowsError(try OpenMedGroundedGeneration(json: "{\"a\":\"\\ud800\"}")) { error in
            XCTAssertEqual(error as? OpenMedGroundedGenerationError, .fieldUnknown)
        }
    }
}

extension OpenMedGroundedGeneration {
    /// The same envelope with claim text taken from `other`, for equality checks.
    fileprivate func withClaimText(from other: OpenMedGroundedGeneration) throws -> OpenMedGroundedGeneration {
        let claims = try zip(self.claims, other.claims).map { parsed, built in
            try OpenMedGroundedClaim(
                text: XCTUnwrap(built.text), evidence: parsed.evidence, support: parsed.support, claimClass: parsed.claimClass)
        }
        return try OpenMedGroundedGeneration(
            capability: capability, regulatoryTier: regulatoryTier, source: source, claims: claims, withheld: withheld,
            abstention: abstention, verification: verification, notice: notice)
    }
}
