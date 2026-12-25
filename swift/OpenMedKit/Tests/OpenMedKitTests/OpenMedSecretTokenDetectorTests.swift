import Foundation
import XCTest

@testable import OpenMedKit

/// Every token is synthetic and built at run time from a prefix and a repeated
/// character. Failure messages name the shape, never the value.
final class OpenMedSecretTokenDetectorTests: XCTestCase {
    private struct Shape {
        let prefix: String
        let lengths: ClosedRange<Int>
        let category: OpenMedSecretTokenCategory
    }

    private static let shapes: [Shape] = [
        Shape(prefix: "github" + "_pat_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "gh" + "p_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "gh" + "o_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "gh" + "u_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "gh" + "s_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "gh" + "r_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "xo" + "xb-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "xo" + "xa-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "xo" + "xp-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "xo" + "xr-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "xo" + "xs-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "xa" + "pp-", lengths: 10...255, category: .accessToken),
        Shape(prefix: "h" + "f_", lengths: 20...255, category: .accessToken),
        Shape(prefix: "ya" + "29.", lengths: 20...255, category: .accessToken),
        Shape(prefix: "AK" + "IA", lengths: 16...16, category: .accessKey),
        Shape(prefix: "AS" + "IA", lengths: 16...16, category: .accessKey),
        Shape(prefix: "AI" + "za", lengths: 30...40, category: .apiKey),
        Shape(prefix: "sk" + "_live_", lengths: 16...255, category: .apiKey),
        Shape(prefix: "sk" + "_test_", lengths: 16...255, category: .apiKey),
        Shape(prefix: "rk" + "_live_", lengths: 16...255, category: .apiKey),
        Shape(prefix: "rk" + "_test_", lengths: 16...255, category: .apiKey),
        Shape(prefix: "s" + "k-", lengths: 20...255, category: .apiKey),
        // The plain `sk-` shape also matches these, so `proj-` and `ant-` count toward its 20.
        Shape(prefix: "s" + "k-proj-", lengths: 15...255, category: .apiKey),
        Shape(prefix: "s" + "k-ant-", lengths: 16...255, category: .apiKey),
        Shape(prefix: "np" + "m_", lengths: 20...255, category: .apiKey),
        Shape(prefix: "py" + "pi-", lengths: 20...255, category: .apiKey),
    ]

    private static let privateKeyKinds = [
        "PRIVATE KEY",
        "RSA PRIVATE KEY",
        "EC PRIVATE KEY",
        "DSA PRIVATE KEY",
        "OPENSSH PRIVATE KEY",
        "ENCRYPTED PRIVATE KEY",
        "PGP PRIVATE KEY BLOCK",
    ]

    private func token(_ prefix: String, _ count: Int) -> String {
        prefix + String(repeating: "A", count: count)
    }

    private func jwt(_ first: Int = 12, _ second: Int = 12, _ third: Int = 12) -> String {
        [token("ey" + "J", first), token("", second), token("", third)].joined(separator: ".")
    }

    private func boundary(_ action: String, _ kind: String) -> String {
        "-----" + action + " " + kind + "-----"
    }

    private func keyBlock(_ kind: String) -> String {
        boundary("BEGIN", kind) + "\nsynthetic-key-material\n" + boundary("END", kind)
    }

    private func detect(_ text: String) -> [OpenMedSecretTokenFinding] {
        OpenMedSecretTokenDetector.detect(in: text)
    }

    private func surface(_ finding: OpenMedSecretTokenFinding, in text: String) -> String {
        String(String.UnicodeScalarView(text.unicodeScalars.dropFirst(finding.start).prefix(finding.end - finding.start)))
    }

    func testEveryShapeYieldsOneFindingAtBothLengthLimits() {
        for shape in Self.shapes {
            for length in Set([shape.lengths.lowerBound, shape.lengths.upperBound]) {
                let value = token(shape.prefix, length)
                let expected = OpenMedSecretTokenFinding(
                    category: shape.category, start: 4, end: 4 + value.count)
                XCTAssertTrue(detect("key=\(value), next") == [expected], "\(shape.prefix) length \(length)")
            }
        }
        XCTAssertEqual(
            detect("jwt \(jwt())."),
            [OpenMedSecretTokenFinding(category: .accessToken, start: 4, end: 4 + jwt().count)])
    }

    func testNearMissLengthsYieldNoFinding() {
        for shape in Self.shapes {
            for length in [shape.lengths.lowerBound - 1, shape.lengths.upperBound + 1] {
                XCTAssertTrue(detect(token(shape.prefix, length)).isEmpty, "\(shape.prefix) length \(length)")
            }
        }
        for value in [jwt(7), jwt(12, 7), jwt(12, 12, 7)] {
            XCTAssertTrue(detect(value).isEmpty, "short JWT segment")
        }
    }

    func testJWTLongerThanThePythonLimitYieldsNoFinding() {
        // "eyJ" and two dots take five of the 4,096 characters.
        XCTAssertEqual(detect(jwt(4075, 8, 8)).count, 1)
        XCTAssertTrue(detect(jwt(4076, 8, 8)).isEmpty)
    }

    func testIncompleteJWTDoesNotHideALaterToken() {
        let text = token("ey" + "J", 12) + "-" + token("ey" + "J", 12) + " " + jwt()
        XCTAssertEqual(
            detect(text),
            [OpenMedSecretTokenFinding(category: .accessToken, start: 32, end: 32 + jwt().count)])
    }

    func testTokensInsideLongerWordsYieldNoFinding() {
        for shape in Self.shapes {
            let value = token(shape.prefix, shape.lengths.lowerBound)
            for text in ["x\(value)", "_\(value)", "9\(value)"] {
                XCTAssertTrue(detect(text).isEmpty, "\(shape.prefix) inside a word")
            }
        }
    }

    func testPlaceholderLikeValuesYieldNoFinding() {
        let placeholders = [
            "", "your-api-key", "your_token", "<API_KEY>", "[REDACTED]", "changeme", "example-value",
            "${API_TOKEN}", "xxxxxxxxxxxxxxxxxxxxxxxx", "************************",
            "gh" + "p_...", "gh" + "p_<token>", "s" + "k-your-key", "h" + "f_xxxx", "AK" + "IA<access-key>",
        ]
        for (index, placeholder) in placeholders.enumerated() {
            XCTAssertTrue(detect("API_KEY=\(placeholder)").isEmpty, "placeholder \(index)")
        }
    }

    func testEveryPrivateKeyKindIsOneSpan() {
        for kind in Self.privateKeyKinds {
            let block = keyBlock(kind)
            let expected = OpenMedSecretTokenFinding(category: .privateKey, start: 8, end: 8 + block.count)
            XCTAssertEqual(detect("payload=\(block)\nnext"), [expected], kind)
        }
    }

    func testUnmatchedBeginCoversTheRestOfTheText() {
        let text = "note 🩺\n" + boundary("BEGIN", "RSA PRIVATE KEY") + "\nsynthetic\n" + boundary("END", "EC PRIVATE KEY") + "\n🔑"
        XCTAssertEqual(
            detect(text),
            [OpenMedSecretTokenFinding(category: .privateKey, start: 7, end: text.unicodeScalars.count)])
    }

    func testRepeatedBeginLinesYieldOneSpan() {
        let text = String(repeating: boundary("BEGIN", "PRIVATE KEY") + "\n", count: 2_000) + "synthetic"
        XCTAssertEqual(detect(text), [OpenMedSecretTokenFinding(category: .privateKey, start: 0, end: text.count)])
    }

    func testEndLinesAndPublicKeysYieldNoFinding() {
        XCTAssertTrue(detect(boundary("END", "PRIVATE KEY")).isEmpty)
        XCTAssertTrue(detect(keyBlock("PUBLIC KEY")).isEmpty)
    }

    func testPrivateKeyBlockWinsOverATokenInsideIt() {
        let block = boundary("BEGIN", "PRIVATE KEY") + "\n" + token("AK" + "IA", 16) + "\n" + boundary("END", "PRIVATE KEY")
        XCTAssertEqual(detect(block), [OpenMedSecretTokenFinding(category: .privateKey, start: 0, end: block.count)])
    }

    func testHigherPriorityWinsOverAnEarlierStart() {
        // The access key (84) sits inside a longer `sk-` match (82).
        let accessKey = token("AK" + "IA", 16)
        let text = token("s" + "k-", 20) + "-" + accessKey
        let start = text.count - accessKey.count
        XCTAssertEqual(
            detect(text), [OpenMedSecretTokenFinding(category: .accessKey, start: start, end: text.count)])
    }

    func testEarlierStartWinsAtEqualPriority() {
        // Both shapes have priority 80, and the npm token sits inside the PyPI one.
        let text = token("py" + "pi-", 20) + "-" + token("np" + "m_", 20)
        XCTAssertEqual(detect(text), [OpenMedSecretTokenFinding(category: .apiKey, start: 0, end: text.count)])
    }

    func testFindingsFollowSourceOrder() {
        let values = [token("gh" + "p_", 24), token("s" + "k-", 24), token("AK" + "IA", 16), jwt(), keyBlock("PRIVATE KEY")]
        let text = values.joined(separator: " 🧬 ")
        let findings = detect(text)
        XCTAssertEqual(findings.map(\.category), [.accessToken, .apiKey, .accessKey, .accessToken, .privateKey])
        XCTAssertTrue(findings.map { surface($0, in: text) } == values)
    }

    func testOffsetsCountUnicodeScalars() throws {
        // One emoji family: 1 character, 5 scalars, 8 UTF-16 units.
        let family = "👩\u{200D}👩\u{200D}👧"
        let value = token("gh" + "p_", 24)
        // A decomposed "é" is 1 character and 2 scalars.
        let text = "\(family) e\u{301} \(value) \(family)"
        let finding = try XCTUnwrap(detect(text).first)
        XCTAssertEqual(finding, OpenMedSecretTokenFinding(category: .accessToken, start: 9, end: 9 + value.count))
        XCTAssertTrue(PostProcessing.scalarSubstring(text, start: finding.start, end: finding.end) == value)
    }

    func testDescriptionAndJSONContainNoMatchedText() throws {
        let value = token("gh" + "p_", 24)
        let finding = try XCTUnwrap(detect("token \(value)").first)
        let json = try JSONEncoder().encode(finding)

        XCTAssertEqual(finding.description, "[access_token] (6:34)")
        for output in [finding.description, String(reflecting: finding), String(decoding: json, as: UTF8.self)] {
            XCTAssertFalse(output.contains(value))
            XCTAssertFalse(output.contains("AAAA"))
        }
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: json) as? [String: Any])
        XCTAssertEqual(Set(object.keys), ["category", "start", "end"])
        XCTAssertEqual(object["category"] as? String, "access_token")
        XCTAssertEqual(try JSONDecoder().decode(OpenMedSecretTokenFinding.self, from: json), finding)
    }
}
