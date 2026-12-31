import Foundation
import XCTest

@testable import OpenMedKit

/// Replays the Python-generated abstention vectors so both runtimes accept the
/// same records and refuse the same payloads with the same codes.
final class MultimodalAbstentionRecordTests: XCTestCase {
    private func fixture() throws -> [String: Any] {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        let data = try Data(contentsOf: root.appending(path: "tests/fixtures/multimodal/abstention_v3.json"))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private func rows(_ key: String) throws -> [[String: Any]] {
        try XCTUnwrap(fixture()[key] as? [[String: Any]])
    }

    func testVocabularyMatchesPythonInOrderWithVersionsAndStages() throws {
        let corpus = try fixture()
        XCTAssertEqual(corpus["synthetic"] as? Bool, true)
        XCTAssertEqual(corpus["latest_schema_version"] as? Int, MultimodalAbstentionRecord.latestSchemaVersion)
        XCTAssertEqual(MultimodalAbstentionStage.allCases.map(\.rawValue), corpus["stages"] as? [String])
        let reasons = try rows("reasons")
        XCTAssertEqual(MultimodalAbstentionReason.allCases.map(\.rawValue), reasons.map { $0["reason"] as? String ?? "" })
        for row in reasons {
            let code = try XCTUnwrap(row["reason"] as? String)
            let reason = try XCTUnwrap(MultimodalAbstentionReason(rawValue: code), code)
            XCTAssertEqual(reason.schemaVersion, row["schema_version"] as? Int, code)
            XCTAssertEqual(reason.isGenerative, reason.schemaVersion == 3, code)
            let stages = try XCTUnwrap(row["stages"] as? [String], code)
            XCTAssertEqual(Set(reason.allowedStages.map(\.rawValue)), Set(stages), code)
        }
    }

    func testSharedRecordsParseToTheSameValuesAndBytes() throws {
        let records = try rows("records")
        XCTAssertFalse(records.isEmpty)
        for row in records {
            let id = try XCTUnwrap(row["id"] as? String)
            let wire = Data(try XCTUnwrap(row["wire"] as? String).utf8)
            let reader = try XCTUnwrap(row["reader_schema_version"] as? Int, id)
            let record = try MultimodalAbstentionRecord.fromJSON(wire, maxSchemaVersion: reader)
            XCTAssertEqual(record.schemaVersion, row["schema_version"] as? Int, id)
            XCTAssertEqual(record.stage.rawValue, row["stage"] as? String, id)
            XCTAssertEqual(record.reason.rawValue, row["reason"] as? String, id)
            XCTAssertEqual(record.toJSON(), wire, id)
        }
    }

    func testSharedRefusalsRaiseTheSameCodes() throws {
        let refusals = try rows("refusals")
        XCTAssertFalse(refusals.isEmpty)
        for row in refusals {
            let id = try XCTUnwrap(row["id"] as? String)
            let wire = Data(try XCTUnwrap(row["wire"] as? String).utf8)
            let reader = try XCTUnwrap(row["reader_schema_version"] as? Int, id)
            let expected = try XCTUnwrap(row["error"] as? String, id)
            XCTAssertThrowsError(try MultimodalAbstentionRecord.fromJSON(wire, maxSchemaVersion: reader), id) { error in
                XCTAssertEqual((error as? MultimodalAbstentionRecordError)?.rawValue, expected, id)
                XCTAssertFalse(String(describing: error).contains("SYNTHETIC"), id)
            }
        }
    }

    func testGenerativeCodesAreVersionThreeAndRefusedBeforeInference() throws {
        let generative = MultimodalAbstentionReason.allCases.filter(\.isGenerative)
        XCTAssertEqual(
            generative.map(\.rawValue),
            [
                "insufficient_evidence", "unsupported_claim", "schema_incomplete",
                "schema_violation", "context_exceeded", "provider_unqualified",
            ])
        for reason in generative {
            for stage in [MultimodalAbstentionStage.inference, .postProcess] {
                let record = try MultimodalAbstentionRecord(stage: stage, reason: reason)
                XCTAssertEqual(record.schemaVersion, 3)
                XCTAssertEqual(try MultimodalAbstentionRecord.fromJSON(record.toJSON()), record)
                XCTAssertThrowsError(try MultimodalAbstentionRecord.fromJSON(record.toJSON(), maxSchemaVersion: 2)) { error in
                    XCTAssertEqual(error as? MultimodalAbstentionRecordError, .schemaVersionNewerThanReader)
                }
            }
            for stage in [MultimodalAbstentionStage.preflight, .decode] {
                XCTAssertThrowsError(try MultimodalAbstentionRecord(stage: stage, reason: reason)) { error in
                    XCTAssertEqual(error as? MultimodalAbstentionRecordError, .reasonNotValidForStage)
                }
            }
        }
    }

    func testReaderVersionMustBeKnown() {
        let wire = Data("{\"schema_version\":1,\"stage\":\"preflight\",\"reason\":\"unsupported_media\"}".utf8)
        for reader in [0, 4, -1, Int.max] {
            XCTAssertThrowsError(try MultimodalAbstentionRecord.fromJSON(wire, maxSchemaVersion: reader)) { error in
                XCTAssertEqual(error as? MultimodalAbstentionRecordError, .readerVersionUnsupported)
            }
        }
    }
}
