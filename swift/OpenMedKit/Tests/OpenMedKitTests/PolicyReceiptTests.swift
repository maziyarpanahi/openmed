import CryptoKit
import Foundation
import XCTest

@testable import OpenMedKit

/// Replays `tests/fixtures/parity/deidentification_receipt_v1.json`, produced
/// with Python's `PolicyReceipt`, through the receipts OpenMedKit attaches to
/// de-identification results, ``OpenMedPolicyReceipt`` parsing and
/// ``OpenMedReceiptVerifier/verifyPolicyReceipt(_:keyID:)``.
final class PolicyReceiptTests: ContractGateTestCase {
    func testPolicyResultsCarryTheSharedReceiptBytes() throws {
        let fixture = try Self.fixture()
        let cases = try XCTUnwrap(fixture["policy_cases"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let text = try XCTUnwrap(entry["text"] as? String, id)
            let policy = try Policy(named: try XCTUnwrap(entry["profile"] as? String, id))
            let detections = try XCTUnwrap(entry["detections"] as? [[String: Any]], id).map { item in
                PolicyDetection(
                    label: try XCTUnwrap(item["label"] as? String, id),
                    start: try XCTUnwrap(item["start"] as? Int, id),
                    end: try XCTUnwrap(item["end"] as? Int, id),
                    confidencePPM: try XCTUnwrap(item["confidence_ppm"] as? Int, id)
                )
            }
            let outcome = try PolicyEngine.decide(policy: policy, text: text, detections: detections)
            let result = OpenMedRedaction.policyResult(
                text,
                outcome: outcome,
                policy: policy,
                receiptOptions: try Self.options(named: entry["options"], in: fixture)
            )

            XCTAssertEqual(result.redactedText, entry["expected_deidentified_text"] as? String, id)
            XCTAssertEqual(String(decoding: result.receipt.canonicalJSON, as: UTF8.self), entry["receipt_json"] as? String, id)
            XCTAssertEqual(result.receipt.receiptDigest, entry["receipt_digest"] as? String, id)
        }
    }

    func testMethodResultsCarryTheSharedReceiptBytes() throws {
        let fixture = try Self.fixture()
        let cases = try XCTUnwrap(fixture["method_cases"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let method = try XCTUnwrap(entry["method"] as? String, id)
            let original = try XCTUnwrap(entry["original_text"] as? String, id)
            let records = try XCTUnwrap(entry["entities"] as? [[String: Any]], id).map { item in
                let start = try XCTUnwrap(item["start"] as? Int, id)
                let end = try XCTUnwrap(item["end"] as? Int, id)
                return DeidentificationResult.PIIEntityRecord(
                    text: PostProcessing.scalarSubstring(original, start: start, end: end),
                    label: try XCTUnwrap(item["label"] as? String, id),
                    start: start,
                    end: end,
                    confidence: 0.9,
                    action: method
                )
            }
            let result = DeidentificationResult(
                originalText: original,
                deidentifiedText: try XCTUnwrap(entry["deidentified_text"] as? String, id),
                piiEntities: records,
                method: method,
                timestamp: Date(timeIntervalSince1970: 0),
                metadata: [:],
                receiptOptions: try Self.options(named: entry["options"], in: fixture)
            )

            XCTAssertEqual(String(decoding: result.receipt.canonicalJSON, as: UTF8.self), entry["receipt_json"] as? String, id)
            XCTAssertEqual(result.receipt.receiptDigest, entry["receipt_digest"] as? String, id)
        }
    }

    func testSharedReceiptsParseAndReencodeByteIdentically() throws {
        let fixture = try Self.fixture()
        let cases =
            try XCTUnwrap(fixture["policy_cases"] as? [[String: Any]])
            + XCTUnwrap(fixture["method_cases"] as? [[String: Any]])

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let json = try XCTUnwrap(entry["receipt_json"] as? String, id)
            let receipt = try OpenMedPolicyReceipt(jsonData: Data(json.utf8))

            XCTAssertEqual(String(decoding: receipt.canonicalJSON, as: UTF8.self), json, id)
            XCTAssertEqual(receipt.receiptDigest, entry["receipt_digest"] as? String, id)
            let decoded = try JSONDecoder().decode(OpenMedPolicyReceipt.self, from: try JSONEncoder().encode(receipt))
            XCTAssertEqual(decoded, receipt, id)
            for planted in try XCTUnwrap(fixture["planted_identifiers"] as? [String]) {
                XCTAssertFalse(json.contains(planted), id)
            }
        }
    }

    func testVerificationVectorsMatchPython() throws {
        let fixture = try Self.fixture()
        let cases = try XCTUnwrap(fixture["verification"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let key = try Self.key(try XCTUnwrap(entry["key"] as? String, id), in: fixture)
            let verifier = try XCTUnwrap(OpenMedReceiptVerifier(key: key), id)
            let outcome = verifier.verifyPolicyReceipt(
                json: try XCTUnwrap(entry["json"] as? String, id),
                keyID: entry["expected_key_id"] as? String
            )

            XCTAssertEqual(outcome.reason.rawValue, entry["reason_code"] as? String, id)
            XCTAssertEqual(outcome.isValid, entry["valid"] as? Bool, id)
            XCTAssertEqual(outcome.receiptDigest, entry["receipt_digest"] as? String, id)
            XCTAssertFalse(String(describing: outcome).contains("hmac"), id)
        }
    }

    func testInvalidVectorsFailWithPythonReasonCodes() throws {
        let cases = try XCTUnwrap(try Self.fixture()["invalid"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)

        for entry in cases {
            let id = try XCTUnwrap(entry["id"] as? String)
            let json = try XCTUnwrap(entry["json"] as? String, id)

            XCTAssertThrowsError(try OpenMedPolicyReceipt(jsonData: Data(json.utf8)), id) { error in
                guard let refusal = error as? OpenMedPolicyReceiptError else {
                    return XCTFail("\(id): expected OpenMedPolicyReceiptError")
                }
                XCTAssertEqual(refusal.reason.rawValue, entry["reason_code"] as? String, id)
                XCTAssertEqual(refusal.field?.rawValue, entry["field"] as? String, id)
            }
        }
    }

    func testPlantedIdentifierNeverReachesASignedReceipt() throws {
        let planted = "Quorble Zyxwick"
        let text = "Patient \(planted) was seen on 2026-03-02."
        let options = try OpenMedReceiptOptions(
            key: SymmetricKey(data: Data("synthetic receipt test key".utf8)),
            keyID: "test-only",
            modelID: "OpenMed/Synthetic-PII-Test-v1",
            issuedAt: "2026-01-02T03:04:05Z"
        )
        let result = try OpenMedRedaction.deidentify(
            text,
            entities: [
                EntityPrediction(label: "full_name", text: planted, confidence: 0.99, start: 8, end: 23),
                EntityPrediction(label: "date", text: "2026-03-02", confidence: 0.99, start: 32, end: 42),
            ],
            policy: try Policy(named: Policy.defaultName),
            receiptOptions: options
        )
        let receiptJSON = String(decoding: result.receipt.canonicalJSON, as: UTF8.self)

        XCTAssertFalse(receiptJSON.contains(planted))
        XCTAssertFalse(receiptJSON.contains("Quorble"))
        XCTAssertFalse(receiptJSON.contains("2026-03-02"))
        XCTAssertEqual(result.receipt.counts["entities"], result.actions.count)
        XCTAssertEqual(result.receipt.labels["model.id"], "openmed:synthetic-pii-test-v1")
        XCTAssertEqual(result.receipt.policy?.policyID, Policy.defaultName)
        XCTAssertEqual(result.receipt.policy?.digest, try Policy(named: Policy.defaultName).digest)

        let method = DeidentificationResult(
            originalText: text,
            deidentifiedText: "Patient [full_name] was seen on [date].",
            piiEntities: [
                .init(text: planted, label: "full_name", start: 8, end: 23, confidence: 0.99, action: "mask")
            ],
            method: "mask",
            timestamp: Date(timeIntervalSince1970: 0),
            metadata: [:],
            receiptOptions: options
        )
        let encoded = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try method.encode()) as? [String: Any])
        let receipt = try JSONSerialization.data(withJSONObject: try XCTUnwrap(encoded["receipt"]))
        XCTAssertFalse(String(decoding: receipt, as: UTF8.self).contains(planted))
    }

    func testSignedReceiptsVerifyWithTheReceiptVerifier() throws {
        let key = SymmetricKey(data: Data("synthetic receipt test key".utf8))
        let result = try OpenMedRedaction.deidentify(
            "Seen on 2026-03-02.",
            entities: [EntityPrediction(label: "date", text: "2026-03-02", confidence: 0.99, start: 8, end: 18)],
            policy: try Policy(named: Policy.defaultName),
            receiptOptions: try OpenMedReceiptOptions(key: key, keyID: "test-only")
        )
        let verifier = try XCTUnwrap(OpenMedReceiptVerifier(key: key))

        let outcome = verifier.verifyPolicyReceipt(result.receipt.canonicalJSON, keyID: "test-only")
        XCTAssertEqual(outcome.reason, .verified)
        XCTAssertEqual(outcome.keyID, "test-only")
        XCTAssertEqual(outcome.receiptDigest, result.receipt.receiptDigest)
        XCTAssertEqual(result.receipt.verify(key: key).reason, .verified)
        XCTAssertEqual(
            result.receipt.verify(key: SymmetricKey(data: Data("another synthetic key".utf8))).reason,
            .signatureMismatch
        )
        XCTAssertEqual(result.receipt.unsigned().verify(key: key).reason, .receiptUnsigned)
        XCTAssertEqual(
            result.receipt.digests["input_text"],
            OpenMedPolicyReceipt.contentDigest(key: key, name: "input_text", content: "Seen on 2026-03-02.")
        )
        // The audit-report verifier is unchanged and still refuses a receipt.
        XCTAssertEqual(verifier.verify(result.receipt.canonicalJSON).reason, .malformed)
    }

    func testEveryResultHasAReceiptByDefault() throws {
        let policyResult = try OpenMedRedaction.deidentify(
            "Seen on 2026-03-02.",
            entities: [EntityPrediction(label: "date", text: "2026-03-02", confidence: 0.99, start: 8, end: 18)],
            policy: try Policy(named: Policy.defaultName)
        )
        XCTAssertFalse(policyResult.receipt.isSigned)
        XCTAssertNil(policyResult.receipt.digests["input_text"])
        XCTAssertEqual(policyResult.receipt.receiptType, "deidentification")
        XCTAssertEqual(policyResult.receipt.sourceSchema, "openmed.deidentification_result.v1")
        XCTAssertEqual(policyResult.receipt.counts, ["entities": 1, "entities.DATE": 1, "actions.mask": 1])

        let methodResult = DeidentificationResult(
            originalText: "Seen on 2026-03-02.",
            deidentifiedText: "Seen on [date].",
            entities: [EntityPrediction(label: "date", text: "2026-03-02", confidence: 0.99, start: 8, end: 18)],
            method: "mask",
            timestamp: Date(timeIntervalSince1970: 0)
        )
        XCTAssertFalse(methodResult.receipt.isSigned)
        XCTAssertNil(methodResult.receipt.policy)
        XCTAssertEqual(methodResult.receipt.labels, ["method": "mask"])
        XCTAssertEqual(methodResult.receipt.counts, ["entities": 1, "entities.DATE": 1, "actions.mask": 1])

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        XCTAssertEqual(try decoder.decode(DeidentificationResult.self, from: try methodResult.encode()), methodResult)
    }

    func testStoredV4ResultWithoutAReceiptDecodesWithAnUnsignedOne() throws {
        let stored = """
            {"deidentified_text":"[full_name] seen.","metadata":{},"method":"mask","num_entities_redacted":1,\
            "original_text":"Synthetic seen.","pii_entities":[{"action":"mask","confidence":0.9,"end":9,\
            "entity_type":"full_name","label":"full_name","start":0,"text":"Synthetic"}],\
            "timestamp":"1970-01-01T00:00:00Z"}
            """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        let result = try decoder.decode(DeidentificationResult.self, from: Data(stored.utf8))

        XCTAssertFalse(result.receipt.isSigned)
        XCTAssertEqual(result.receipt.counts["entities"], 1)
        XCTAssertEqual(result.receipt.labels["method"], "mask")
    }

    func testOptionsAndConstructionRefuseBadInputsWithoutEchoingThem() {
        let planted = "Quorble-Zyxwick-0042"
        XCTAssertThrowsError(try OpenMedReceiptOptions(key: SymmetricKey(data: Data()))) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.signingKeyMissing))
        }
        XCTAssertThrowsError(try OpenMedReceiptOptions(keyID: "-\(planted)")) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.keyIDInvalid, field: .signatureKeyID))
            XCTAssertFalse(String(describing: $0).contains(planted))
        }
        XCTAssertThrowsError(try OpenMedReceiptOptions(modelDigest: planted)) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.digestInvalid, field: .digests))
        }
        XCTAssertThrowsError(try OpenMedReceiptOptions(issuedAt: "2026-01-02 03:04:05")) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.timestampInvalid, field: .issuedAt))
        }
        XCTAssertThrowsError(try OpenMedPolicyReceipt(receiptType: "deidentification", decision: planted)) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.tokenInvalid, field: .decision))
        }
        XCTAssertThrowsError(try OpenMedReceiptPolicy(policyID: "x", digest: planted)) {
            XCTAssertEqual($0 as? OpenMedPolicyReceiptError, OpenMedPolicyReceiptError(.digestInvalid, field: .policyDigest))
        }

        let options = try? OpenMedReceiptOptions(
            key: SymmetricKey(data: Data("synthetic receipt test key".utf8)),
            modelID: "synthetic/../\(planted)"
        )
        XCTAssertEqual(options?.modelLabel, "local")
        XCTAssertFalse(String(describing: options).contains(planted))
        XCTAssertFalse(String(describing: options).contains("synthetic receipt test key"))
    }

    func testPublicConstructionNormalizesAndSigns() throws {
        let receipt = try OpenMedPolicyReceipt(
            receiptType: "deidentification",
            decision: "completed",
            reasonCodes: ["b_code", "a_code", "b_code"],
            counts: ["entities": 2],
            flags: ["mapping_returned": false]
        )
        XCTAssertEqual(receipt.reasonCodes, ["a_code", "b_code"])
        XCTAssertThrowsError(try receipt.signed(with: SymmetricKey(data: Data()), keyID: "test-only"))

        let key = SymmetricKey(data: Data("synthetic receipt test key".utf8))
        let signed = try receipt.signed(with: key, keyID: "test-only")
        XCTAssertEqual(signed.receiptDigest, receipt.receiptDigest)
        XCTAssertEqual(signed.verify(key: key, keyID: "test-only").reason, .verified)
        XCTAssertEqual(signed.verify(key: key, keyID: "other").reason, .signatureKeyMismatch)
        XCTAssertEqual(try OpenMedPolicyReceipt(jsonData: signed.canonicalJSON), signed)
        XCTAssertEqual(String(describing: signed), "OpenMedPolicyReceipt(deidentification, completed, signed)")
    }

    // MARK: - Helpers

    private static func fixture() throws -> [String: Any] {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        let data = try ContractGateReporter.read(
            root.appending(path: "tests/fixtures/parity/deidentification_receipt_v1.json"))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private static func key(_ keyID: String, in fixture: [String: Any]) throws -> SymmetricKey {
        let keys = try XCTUnwrap(fixture["test_keys"] as? [[String: Any]])
        let entry = try XCTUnwrap(keys.first { $0["key_id"] as? String == keyID })
        XCTAssertEqual(entry["test_only"] as? Bool, true)
        return SymmetricKey(data: Data(try XCTUnwrap(entry["material"] as? String).utf8))
    }

    private static func options(named name: Any?, in fixture: [String: Any]) throws -> OpenMedReceiptOptions {
        let all = try XCTUnwrap(fixture["options"] as? [[String: Any]])
        let entry = try XCTUnwrap(all.first { $0["id"] as? String == name as? String })
        let keyID = entry["key_id"] as? String
        return try OpenMedReceiptOptions(
            key: try keyID.map { try key($0, in: fixture) },
            keyID: keyID ?? OpenMedReceiptOptions.defaultKeyID,
            modelID: entry["model_id"] as? String,
            modelFormat: entry["model_format"] as? String,
            modelRevision: entry["model_revision"] as? String,
            modelDigest: entry["model_digest"] as? String,
            bundleDigest: entry["bundle_digest"] as? String,
            issuedAt: entry["issued_at"] as? String
        )
    }
}
