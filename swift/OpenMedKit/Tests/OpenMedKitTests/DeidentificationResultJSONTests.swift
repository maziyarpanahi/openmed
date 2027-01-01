import Foundation
import XCTest

@testable import OpenMedKit

final class DeidentificationResultJSONTests: XCTestCase {
    func testDeidentificationResultEncodesPythonSchemaKeys() throws {
        let original = "Alex Example has ID TEST-123."
        let entities = [
            EntityPrediction(
                label: "full_name",
                text: "Alex Example",
                confidence: 1.0,
                start: 0,
                end: 12
            ),
            EntityPrediction(
                label: "medical_record_number",
                text: "TEST-123",
                confidence: 0.5,
                start: 20,
                end: 28
            ),
        ]
        let result = DeidentificationResult(
            originalText: original,
            deidentifiedText: "[FULL_NAME] has ID [MEDICAL_RECORD_NUMBER].",
            entities: entities,
            method: "mask",
            timestamp: Date(timeIntervalSince1970: 0)
        )

        let json = try result.toJSON()
        // Evidence digests are keyed per process; compare them structurally.
        let evidence = try result.piiEntities.map { record in
            String(decoding: try JSONEncoder.sortedCompact.encode(record.evidence), as: UTF8.self)
        }
        let expected = """
            {"deidentified_text":"[FULL_NAME] has ID [MEDICAL_RECORD_NUMBER].","metadata":{},"method":"mask","num_entities_redacted":2,"original_text":"Alex Example has ID TEST-123.","pii_entities":[{"action":"mask","confidence":1,"end":12,"entity_type":"full_name","evidence":\(evidence[0]),"label":"full_name","start":0,"text":"Alex Example"},{"action":"mask","confidence":0.5,"end":28,"entity_type":"medical_record_number","evidence":\(evidence[1]),"label":"medical_record_number","start":20,"text":"TEST-123"}],"receipt":{"count_bands":{},"counts":{"actions.mask":2,"entities":2,"entities.ID_NUM":1,"entities.PERSON":1},"decision":"completed","digests":{},"evidence":[],"flags":{"mapping_returned":false},"issued_at":null,"labels":{"method":"mask"},"policy":null,"reason_codes":[],"receipt_type":"deidentification","schema_version":1,"signature":null,"source_schema":"openmed.deidentification_result.v1"},"timestamp":"1970-01-01T00:00:00Z"}
            """
        XCTAssertEqual(json, expected)

        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        )
        let records = try XCTUnwrap(object["pii_entities"] as? [[String: Any]])
        XCTAssertEqual(
            Set(records[0].keys),
            ["action", "confidence", "end", "entity_type", "evidence", "label", "start", "text"]
        )
        XCTAssertNil(records[0]["entityType"])
        let locator = try XCTUnwrap((records[1]["evidence"] as? [[String: Any]])?.first)
        XCTAssertEqual(locator["kind"] as? String, "text_span")
        XCTAssertEqual(locator["location"] as? [String: Int], ["start": 20, "end": 28])
        XCTAssertFalse(evidence.joined().contains("TEST-123"))
    }

    func testDeidentificationResultJSONIsDeterministic() throws {
        let result = DeidentificationResult(
            originalText: "Sample patient token.",
            deidentifiedText: "[FULL_NAME] token.",
            piiEntities: [
                .init(
                    text: "Sample patient",
                    label: "full_name",
                    start: 0,
                    end: 14,
                    confidence: 1.0,
                    action: "mask"
                )
            ],
            method: "mask",
            timestamp: Date(timeIntervalSince1970: 0)
        )

        XCTAssertEqual(try result.toJSON(), try result.toJSON())
    }
}

extension JSONEncoder {
    fileprivate static var sortedCompact: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }
}
