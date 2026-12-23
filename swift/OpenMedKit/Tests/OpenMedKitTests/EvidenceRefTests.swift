import CryptoKit
import Foundation
import XCTest

@testable import OpenMedKit

/// Replays `tests/fixtures/parity/evidence_ref_v1.json`, produced by Python's
/// `EvidenceRef`, through ``OpenMedEvidenceRef`` and the typed span evidence of
/// ``OpenMedContractSpan``, and checks the text locators the de-identification
/// paths attach.
final class EvidenceRefTests: ContractGateTestCase {
    /// Synthetic planted material: it must never reach a description or a locator.
    private static let sentinel = "Quorble Zyxwick MRN-PLANTED-0042"

    func testSharedVectorsDecodeAndReencodeByteIdentically() throws {
        let fixture = try Self.fixture()
        XCTAssertEqual(fixture["schema"] as? String, "openmed.evidence_ref_vectors")
        XCTAssertEqual(fixture["version"] as? Int, 1)
        let cases = try XCTUnwrap(fixture["valid"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let json = try XCTUnwrap(entry["json"] as? String, id)
            let ref = try OpenMedEvidenceRef(jsonData: Data(json.utf8))

            XCTAssertEqual(String(decoding: ref.canonicalJSON, as: UTF8.self), json, id)
            XCTAssertEqual(ref.refDigest, entry["ref_digest"] as? String, id)
            let decoded = try JSONDecoder().decode(OpenMedEvidenceRef.self, from: Data(json.utf8))
            XCTAssertEqual(decoded, ref, id)
            let encoded = try JSONEncoder().encode(ref)
            XCTAssertEqual(try JSONDecoder().decode(OpenMedEvidenceRef.self, from: encoded), ref, id)
        }
    }

    func testInvalidVectorsFailWithPythonReasonCodes() throws {
        let cases = try XCTUnwrap(try Self.fixture()["invalid"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let json = try XCTUnwrap(entry["json"] as? String, id)
            let reason = try XCTUnwrap(entry["reason_code"] as? String, id)
            let field = entry["field"] as? String

            XCTAssertThrowsError(try OpenMedEvidenceRef(jsonData: Data(json.utf8)), id) { error in
                guard let refusal = error as? OpenMedEvidenceRefError else {
                    return XCTFail("\(id): expected OpenMedEvidenceRefError")
                }
                XCTAssertEqual(refusal.reason.rawValue, reason, id)
                XCTAssertEqual(refusal.field?.rawValue, field, id)
                XCTAssertFalse(String(describing: refusal).contains("SYNTHETIC-SURFACE-TEXT"), id)
            }
        }
    }

    func testTextLocatorsMatchPythonKeyedDigests() throws {
        let fixture = try Self.fixture()
        let key = try Self.testKey(fixture)
        let cases = try XCTUnwrap(fixture["text_locators"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let text = try XCTUnwrap(entry["text"] as? String, id)
            let start = try XCTUnwrap(entry["start"] as? Int, id)
            let end = try XCTUnwrap(entry["end"] as? Int, id)
            let covered = PostProcessing.scalarSubstring(text, start: start, end: end)
            let ref = try OpenMedEvidenceRef.textSpan(
                covering: covered,
                start: start,
                end: end,
                key: key,
                evidenceType: try XCTUnwrap(entry["evidence_type"] as? String, id),
                locator: entry["locator"] as? String
            )

            let expected = try XCTUnwrap(entry["expected"] as? String, id)
            XCTAssertEqual(String(decoding: ref.canonicalJSON, as: UTF8.self), expected, id)
            XCTAssertFalse(expected.contains(covered), id)
        }
    }

    func testStoredV4SpanPayloadsDecodeWithAnEmptyListAndANote() throws {
        let cases = try XCTUnwrap(try Self.fixture()["legacy_spans"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let record = try XCTUnwrap(entry["span"] as? [String: Any], id)
            let span = try JSONDecoder().decode(
                OpenMedContractSpan.self,
                from: try JSONSerialization.data(withJSONObject: record)
            )

            XCTAssertEqual(span.evidence, [], id)
            XCTAssertEqual(span.evidenceDecodingNote?.rawValue, entry["expected_note"] as? String, id)
            XCTAssertEqual(span.docId, record["doc_id"] as? String, id)
            let encoded = try XCTUnwrap(
                JSONSerialization.jsonObject(with: try JSONEncoder().encode(span)) as? [String: Any],
                id
            )
            XCTAssertEqual((encoded["evidence"] as? [Any])?.count, 0, id)
            XCTAssertNil(encoded["evidenceDecodingNote"], id)
            XCTAssertNil(encoded["evidence_decoding_note"], id)
        }
    }

    func testTypedSpanEvidenceRoundTripsWithoutANote() throws {
        let key = SymmetricKey(data: Data("synthetic evidence test key".utf8))
        let locator = try OpenMedEvidenceRef.textSpan(covering: Self.sentinel, start: 3, end: 35, key: key)
        let manifest = try OpenMedEvidenceRef.digest(
            "sha256:" + String(repeating: "0", count: 64),
            evidenceType: "round_manifest",
            mediaType: "application/json"
        )
        let span = OpenMedContractSpan(
            docId: "synthetic-doc",
            start: 3,
            end: 35,
            textHash: OpenMedEvidenceRef.hmacTextHash(Self.sentinel, key: key),
            entityType: "full_name",
            canonicalLabel: .firstName,
            policyLabel: .directIdentifier,
            regulatoryTags: [],
            score: nil,
            detector: nil,
            evidence: [locator, manifest],
            action: .mask,
            replacement: "[FIRST_NAME]",
            reversibleId: nil,
            section: nil,
            metadata: [:]
        )

        let data = try JSONEncoder().encode(span)
        let decoded = try JSONDecoder().decode(OpenMedContractSpan.self, from: data)
        XCTAssertEqual(decoded, span)
        XCTAssertNil(decoded.evidenceDecodingNote)
        XCTAssertEqual(decoded.evidence.map(\.kind), [.textSpan, .digest])
        XCTAssertEqual(decoded.evidence.first?.location, OpenMedEvidenceRef.TextLocation(start: 3, end: 35))
        XCTAssertFalse(String(decoding: data, as: UTF8.self).contains(Self.sentinel))
    }

    func testInvalidTypedEvidenceFailsTheSpanWithoutEchoingIt() throws {
        let record: [String: Any] = [
            "schema_version": 1, "doc_id": "synthetic-doc", "start": 0, "end": 4,
            "text_hash": "hmac-sha256:" + String(repeating: "a", count: 64), "entity_type": "full_name",
            "canonical_label": "FIRST_NAME", "policy_label": "DIRECT_IDENTIFIER", "regulatory_tags": [String](),
            "score": NSNull(), "detector": NSNull(),
            "evidence": [["kind": "text_span", "evidence_type": "text", "digest": Self.sentinel, "schema_version": 1]],
            "action": "mask", "replacement": NSNull(), "reversible_id": NSNull(), "section": NSNull(),
            "metadata": [String: Any](),
        ]

        XCTAssertThrowsError(
            try JSONDecoder().decode(OpenMedContractSpan.self, from: try JSONSerialization.data(withJSONObject: record))
        ) { error in
            let message = String(describing: error)
            XCTAssertTrue(message.contains("digest: digest_invalid"))
            XCTAssertFalse(message.contains(Self.sentinel))
        }
    }

    func testValidationRefusesBadRangesAndLocationsOnDigests() {
        let digest = "sha256:" + String(repeating: "1", count: 64)
        XCTAssertThrowsError(try OpenMedEvidenceRef.textSpan(digest: digest, start: 4, end: 4)) {
            XCTAssertEqual($0 as? OpenMedEvidenceRefError, OpenMedEvidenceRefError(.locationInvalid, field: .location))
        }
        XCTAssertThrowsError(
            try OpenMedEvidenceRef(
                kind: .digest,
                evidenceType: "text",
                digest: digest,
                location: .init(start: 0, end: 1)
            )
        ) {
            XCTAssertEqual($0 as? OpenMedEvidenceRefError, OpenMedEvidenceRefError(.locationNotAllowed, field: .location))
        }
        XCTAssertThrowsError(try OpenMedEvidenceRef.digest(digest, evidenceType: "text", locator: "/synthetic/path")) {
            XCTAssertEqual($0 as? OpenMedEvidenceRefError, OpenMedEvidenceRefError(.locatorInvalid, field: .locator))
        }
    }

    func testDeidentificationResultRecordsCarryOneTextLocatorEach() throws {
        let original = "Seen: \(Self.sentinel) today."
        let result = DeidentificationResult(
            originalText: original,
            deidentifiedText: "Seen: [FULL_NAME] today.",
            entities: [
                EntityPrediction(label: "full_name", text: Self.sentinel, confidence: 0.9, start: 6, end: 38)
            ],
            method: "mask",
            timestamp: Date(timeIntervalSince1970: 0)
        )

        let record = try XCTUnwrap(result.piiEntities.first)
        XCTAssertEqual(record.evidence.count, 1)
        let locator = try XCTUnwrap(record.evidence.first)
        XCTAssertEqual(locator.kind, .textSpan)
        XCTAssertEqual(locator.evidenceType, "text")
        XCTAssertEqual(locator.location, OpenMedEvidenceRef.TextLocation(start: 6, end: 38))
        XCTAssertTrue(locator.digest.hasPrefix("hmac-sha256:"))
        XCTAssertNotEqual(locator.digest, "hmac-sha256:" + SHA256.hash(data: Data(Self.sentinel.utf8)).hexString)
        XCTAssertFalse(String(decoding: locator.canonicalJSON, as: UTF8.self).contains(Self.sentinel))

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(DeidentificationResult.self, from: try result.encode())
        XCTAssertEqual(decoded.piiEntities.first?.evidence, record.evidence)
    }

    func testStoredV4ResultWithMappingEvidenceStillDecodes() throws {
        let stored = """
            {"deidentified_text":"[FULL_NAME] seen.","metadata":{},"method":"mask","num_entities_redacted":1,\
            "original_text":"Synthetic seen.","pii_entities":[{"action":"mask","confidence":0.9,"end":9,\
            "entity_type":"full_name","evidence":{"rule":"synthetic_rule"},"label":"full_name","start":0,\
            "text":"Synthetic"}],"timestamp":"1970-01-01T00:00:00Z"}
            """
        let without = stored.replacingOccurrences(of: #""evidence":{"rule":"synthetic_rule"},"#, with: "")
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        for json in [stored, without] {
            let result = try decoder.decode(DeidentificationResult.self, from: Data(json.utf8))
            XCTAssertEqual(result.piiEntities.first?.evidence, [])
            XCTAssertEqual(result.piiEntities.first?.start, 0)
        }
    }

    func testPolicyActionsCarryOneTextLocatorEach() throws {
        let text = "Patient \(Self.sentinel) was seen."
        let policy = try Policy(named: Policy.defaultName)
        let result = try OpenMedRedaction.deidentify(
            text,
            entities: [EntityPrediction(label: "full_name", text: Self.sentinel, confidence: 0.99, start: 8, end: 40)],
            policy: policy
        )

        XCTAssertFalse(result.actions.isEmpty)
        for action in result.actions {
            XCTAssertEqual(action.evidence.count, 1)
            let locator = try XCTUnwrap(action.evidence.first)
            XCTAssertEqual(locator.location, OpenMedEvidenceRef.TextLocation(start: action.start, end: action.end))
            XCTAssertFalse(String(decoding: locator.canonicalJSON, as: UTF8.self).contains(Self.sentinel))
        }
    }

    func testProcessLocatorsAreStableWithinAProcess() throws {
        let first = try XCTUnwrap(OpenMedEvidenceRef.processTextLocator(in: Self.sentinel, start: 0, end: 7))
        let second = try XCTUnwrap(OpenMedEvidenceRef.processTextLocator(in: Self.sentinel, start: 0, end: 7))
        XCTAssertEqual(first, second)
        XCTAssertNil(OpenMedEvidenceRef.processTextLocator(in: Self.sentinel, start: 3, end: 3))
        XCTAssertNil(OpenMedEvidenceRef.processTextLocator(in: Self.sentinel, start: 0, end: 999))
        XCTAssertEqual(String(describing: first), "OpenMedEvidenceRef(text_span, text [0, 7))")
    }

    // MARK: - Helpers

    private static func fixture() throws -> [String: Any] {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        let data = try ContractGateReporter.read(root.appending(path: "tests/fixtures/parity/evidence_ref_v1.json"))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private static func testKey(_ fixture: [String: Any]) throws -> SymmetricKey {
        let key = try XCTUnwrap((fixture["test_keys"] as? [[String: Any]])?.first)
        XCTAssertEqual(key["test_only"] as? Bool, true)
        XCTAssertEqual(key["encoding"] as? String, "utf-8")
        return SymmetricKey(data: Data(try XCTUnwrap(key["material"] as? String).utf8))
    }
}

extension SHA256.Digest {
    fileprivate var hexString: String { map { String(format: "%02x", $0) }.joined() }
}
