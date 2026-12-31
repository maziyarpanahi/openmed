import Foundation
import XCTest

@testable import OpenMedKit

#if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
    import FoundationModels
#endif

final class OpenMedFoundationModelsErrorTests: XCTestCase {
    static let sentinel = "OMKSENTINEL7Q4Z"

    func testFailureClassesMapToSharedAbstentionCodes() {
        let expected: [OpenMedFoundationModelsFailure: MultimodalAbstentionReason] = [
            .contextExceeded: .contextExceeded,
            .guardrailViolation: .policyRefused,
            .refusal: .policyRefused,
            .unsupportedLanguage: .languageUnsupported,
            .assetsUnavailable: .providerUnavailable,
            .rateLimited: .resourceLimit,
            .concurrentRequests: .providerUnavailable,
            .decodingFailure: .schemaViolation,
            .unsupportedGuide: .schemaViolation,
            .unrecognized: .providerUnavailable,
        ]
        XCTAssertEqual(Set(expected.keys), Set(OpenMedFoundationModelsFailure.allCases))
        for (failure, code) in expected {
            XCTAssertEqual(failure.abstention, code, failure.rawValue)
            XCTAssertEqual(failure.localizedDescription, failure.rawValue)
        }
    }

    func testContextEstimateRoundsUpAndCountsTheOutputCeiling() {
        typealias Estimate = OpenMedFoundationModelsContextEstimate
        XCTAssertEqual(Estimate.promptTokens(instructions: "", prompt: ""), Estimate.templateOverheadTokens)
        XCTAssertEqual(Estimate.promptTokens(instructions: "ab", prompt: "cd"), 2 + Estimate.templateOverheadTokens)
        // Multi-byte text counts by UTF-8 bytes, not characters.
        XCTAssertEqual(Estimate.promptTokens(instructions: "", prompt: "ééé"), 2 + Estimate.templateOverheadTokens)
        XCTAssertFalse(Estimate.exceeds(limit: nil, instructions: "", prompt: String(repeating: "a", count: 100_000), maxOutputTokens: 1))
        XCTAssertFalse(Estimate.exceeds(limit: Estimate.templateOverheadTokens + 10, instructions: "", prompt: "abc", maxOutputTokens: 9))
        XCTAssertTrue(Estimate.exceeds(limit: Estimate.templateOverheadTokens + 10, instructions: "", prompt: "abc", maxOutputTokens: 10))
    }

    func testAdapterSourceHasNoLoggingCalls() throws {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<3 { root.deleteLastPathComponent() }
        let text = try String(
            contentsOf: root.appending(path: "Sources/OpenMedKit/OpenMedFoundationModelsRuntime.swift"),
            encoding: .utf8
        )
        for forbidden in ["print(", "debugPrint(", "dump(", "NSLog(", "os_log(", "Logger(", "import os"] {
            XCTAssertFalse(text.contains(forbidden), "the adapter must not log: found \(forbidden)")
        }
    }

    #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
        private static var skip: XCTSkip { XCTSkip("FoundationModels needs iOS 26, macOS 26 or visionOS 26") }

        @available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
        private static func generationErrors(
            _ detail: String
        ) -> [(LanguageModelSession.GenerationError, OpenMedFoundationModelsFailure, MultimodalAbstentionReason)] {
            let context = LanguageModelSession.GenerationError.Context(debugDescription: detail)
            return [
                (.exceededContextWindowSize(context), .contextExceeded, .contextExceeded),
                (.guardrailViolation(context), .guardrailViolation, .policyRefused),
                (.refusal(.init(transcriptEntries: []), context), .refusal, .policyRefused),
                (.unsupportedLanguageOrLocale(context), .unsupportedLanguage, .languageUnsupported),
                (.assetsUnavailable(context), .assetsUnavailable, .providerUnavailable),
                (.rateLimited(context), .rateLimited, .resourceLimit),
                (.concurrentRequests(context), .concurrentRequests, .providerUnavailable),
                (.decodingFailure(context), .decodingFailure, .schemaViolation),
                (.unsupportedGuide(context), .unsupportedGuide, .schemaViolation),
            ]
        }

        @available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
        private func runtime(
            _ factory: FakeFoundationModelsSessionFactory,
            contextTokenLimit: Int? = 4_096
        ) throws -> OpenMedFoundationModelsRuntime {
            try OpenMedFoundationModelsRuntime(
                sessionFactory: factory,
                probe: FakeFoundationModelsProbe(.available),
                contextTokenLimit: contextTokenLimit
            )
        }

        func testEachGenerationErrorMapsToItsCodeThroughAFakeSession() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            for (error, failure, code) in Self.generationErrors("synthetic detail") {
                XCTAssertEqual(OpenMedFoundationModelsRuntime.failure(for: error), failure)
                let factory = FakeFoundationModelsSessionFactory(snapshots: ["partial"], failure: error)
                let result = try await runtime(factory).generate(OpenMedGenerationRequest(prompt: "Synthetic."))

                XCTAssertEqual(result.finishReason, .abstained, failure.rawValue)
                XCTAssertEqual(result.abstention, code, failure.rawValue)
                XCTAssertNil(result.text, "a failed generation releases no partial text")
                XCTAssertNotNil(result.notice)
            }
        }

        func testUnknownErrorsMapToProviderUnavailable() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            XCTAssertEqual(OpenMedFoundationModelsRuntime.failure(for: SentinelFrameworkFailure(detail: "x")), .unrecognized)
            XCTAssertEqual(OpenMedFoundationModelsRuntime.failure(for: OpenMedFoundationModelsFailure.rateLimited), .rateLimited)
        }

        func testOversizedPromptAbstainsBeforeTheSessionIsCalled() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["never"])
            let oversized = String(repeating: "synthetic ", count: 2_000)
            let result = try await runtime(factory).generate(OpenMedGenerationRequest(prompt: oversized))

            XCTAssertEqual(result.finishReason, .abstained)
            XCTAssertEqual(result.abstention, .contextExceeded)
            XCTAssertNil(result.text)
            XCTAssertTrue(factory.createdSessions.isEmpty)
            XCTAssertTrue(factory.receivedPrompts.isEmpty)
        }

        func testOutputCeilingCountsTowardTheContextWindow() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["ok"])
            let tooLarge = try await runtime(factory).generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 4_096))
            let fits = try await runtime(factory).generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 256))
            let unlimited = try await runtime(factory, contextTokenLimit: nil)
                .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 4_096))

            XCTAssertEqual(tooLarge.abstention, .contextExceeded)
            XCTAssertEqual(fits.finishReason, .stop)
            XCTAssertEqual(unlimited.finishReason, .stop)
            XCTAssertEqual(factory.createdSessions.count, 2)
        }

        func testSentinelInAFrameworkErrorNeverSurfaces() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let detail = "prompt fragment \(Self.sentinel)"
            for (error, _, _) in Self.generationErrors(detail) {
                let failure = OpenMedFoundationModelsRuntime.failure(for: error)
                let factory = FakeFoundationModelsSessionFactory(snapshots: ["partial \(Self.sentinel)"], failure: error)
                var events: [OpenMedGenerationEvent] = []
                for try await event in try runtime(factory).stream(
                    OpenMedGenerationRequest(prompt: "Synthetic.", releasePolicy: .holdUntilValidated)
                ) {
                    events.append(event)
                }
                var dumped = ""
                dump(events, to: &dumped)
                let renderings = [
                    String(describing: failure), String(reflecting: failure), failure.localizedDescription,
                    String(describing: events), String(reflecting: events), dumped,
                ]
                for rendering in renderings {
                    XCTAssertFalse(rendering.contains(Self.sentinel), failure.rawValue)
                }
            }
        }
    #endif
}
