import Foundation
import XCTest

@testable import OpenMedKit

/// Records every session the adapter asks for and replays scripted snapshots.
/// It never touches the real framework.
final class FakeFoundationModelsSessionFactory: OpenMedFoundationModelsSessionFactory, @unchecked Sendable {
    struct Session: Equatable {
        let model: OpenMedFoundationModelsModelDescriptor
        let instructions: String
        let tools: [OpenMedFoundationModelsSessionTool]
    }

    private let lock = NSLock()
    private let snapshots: [String]
    private let failure: (any Error)?
    private let beforeSnapshot: (@Sendable (Int) async -> Void)?
    private var sessions: [Session] = []
    private var prompts: [String] = []
    private var options: [OpenMedFoundationModelsSessionOptions] = []

    init(
        snapshots: [String],
        failure: (any Error)? = nil,
        beforeSnapshot: (@Sendable (Int) async -> Void)? = nil
    ) {
        self.snapshots = snapshots
        self.failure = failure
        self.beforeSnapshot = beforeSnapshot
    }

    var createdSessions: [Session] { lock.withLock { sessions } }
    var receivedPrompts: [String] { lock.withLock { prompts } }
    var receivedOptions: [OpenMedFoundationModelsSessionOptions] { lock.withLock { options } }

    func makeSession(
        model: OpenMedFoundationModelsModelDescriptor,
        instructions: String,
        tools: [OpenMedFoundationModelsSessionTool]
    ) throws -> any OpenMedFoundationModelsTextSession {
        lock.withLock { sessions.append(Session(model: model, instructions: instructions, tools: tools)) }
        return FakeFoundationModelsTextSession(factory: self)
    }

    fileprivate func stream(
        prompt: String,
        options requestOptions: OpenMedFoundationModelsSessionOptions
    ) -> AsyncThrowingStream<String, Error> {
        lock.withLock {
            prompts.append(prompt)
            options.append(requestOptions)
        }
        let snapshots = snapshots
        let failure = failure
        let beforeSnapshot = beforeSnapshot
        return AsyncThrowingStream { continuation in
            let task = Task {
                for (index, snapshot) in snapshots.enumerated() {
                    await beforeSnapshot?(index)
                    guard !Task.isCancelled else {
                        continuation.finish(throwing: CancellationError())
                        return
                    }
                    continuation.yield(snapshot)
                    await Task.yield()
                }
                if let failure {
                    continuation.finish(throwing: failure)
                } else {
                    continuation.finish()
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private struct FakeFoundationModelsTextSession: OpenMedFoundationModelsTextSession {
    let factory: FakeFoundationModelsSessionFactory

    func streamResponse(
        to prompt: String,
        options: OpenMedFoundationModelsSessionOptions
    ) -> AsyncThrowingStream<String, Error> {
        factory.stream(prompt: prompt, options: options)
    }
}

/// An arbitrary framework-style failure whose description carries a sentinel.
struct SentinelFrameworkFailure: Error, CustomStringConvertible, CustomDebugStringConvertible {
    let detail: String
    var description: String { detail }
    var debugDescription: String { detail }
}

final class OpenMedFoundationModelsRuntimeTests: XCTestCase {
    static let sentinel = "OMKSENTINEL7Q4Z"

    private func events(
        _ runtime: some OpenMedGenerativeRuntime,
        _ request: OpenMedGenerationRequest
    ) async throws -> [OpenMedGenerationEvent] {
        var collected: [OpenMedGenerationEvent] = []
        for try await event in runtime.stream(request) {
            collected.append(event)
        }
        return collected
    }

    private func deltas(_ events: [OpenMedGenerationEvent]) -> [String] {
        events.compactMap { event in
            if case .delta(let text) = event { return text }
            return nil
        }
    }

    private func final(_ events: [OpenMedGenerationEvent]) -> OpenMedGenerationResult? {
        guard case .final(let result) = events.last else { return nil }
        return result
    }

    #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
        @available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
        private func runtime(
            _ factory: FakeFoundationModelsSessionFactory,
            status: OpenMedFoundationModelsModelStatus = .available
        ) throws -> OpenMedFoundationModelsRuntime {
            try OpenMedFoundationModelsRuntime(
                sessionFactory: factory,
                probe: FakeFoundationModelsProbe(status),
                contextTokenLimit: 4_096
            )
        }

        static var skip: XCTSkip { XCTSkip("FoundationModels needs iOS 26, macOS 26 or visionOS 26") }

        func testStreamsDeltasFromCumulativeSnapshotsAndFinishesWithStop() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["Syn", "Synthetic", "Synthetic note."])
            let collected = try await events(
                runtime(factory),
                OpenMedGenerationRequest(prompt: "Summarize.", releasePolicy: .visibleAfterReasoning)
            )

            XCTAssertEqual(deltas(collected), ["Syn", "thetic", " note."])
            let result = try XCTUnwrap(final(collected))
            XCTAssertEqual(result.finishReason, .stop)
            XCTAssertEqual(result.text, "Synthetic note.")
            XCTAssertEqual(result.metadata.runtimeID, OpenMedFoundationModelsRuntime.runtimeID)
            XCTAssertEqual(result.metadata.contextTokenLimit, 4_096)
            XCTAssertTrue(result.metadata.localOnly)
        }

        func testHoldUntilValidatedReleasesNoDelta() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["{", #"{"a":1}"#])
            let collected = try await events(runtime(factory), OpenMedGenerationRequest(prompt: "Extract."))

            XCTAssertTrue(deltas(collected).isEmpty)
            XCTAssertEqual(collected.count, 1)
            XCTAssertEqual(final(collected)?.text, #"{"a":1}"#)
        }

        func testRewrittenSnapshotReleasesOnlyExtensionsAndFinalIsCanonical() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["Draft", "Final text", "Final text."])
            let collected = try await events(
                runtime(factory),
                OpenMedGenerationRequest(prompt: "Write.", releasePolicy: .visibleAfterReasoning)
            )

            XCTAssertEqual(deltas(collected), ["Draft"])
            XCTAssertEqual(final(collected)?.text, "Final text.")
        }

        func testSessionsAreCreatedWithAnEmptyToolListAndFixedInstructions() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["ok"])
            let request = OpenMedGenerationRequest(
                messages: [
                    OpenMedGenerationMessage(role: .system, content: "Return one sentence."),
                    OpenMedGenerationMessage(role: .user, content: "Synthetic note."),
                ]
            )
            _ = try await runtime(factory).generate(request)

            XCTAssertEqual(factory.createdSessions.count, 1)
            XCTAssertEqual(factory.createdSessions.first?.tools, [])
            XCTAssertEqual(factory.createdSessions.first?.model, .systemDefault)
            XCTAssertEqual(factory.createdSessions.first?.instructions, OpenMedFoundationModelsRuntime.instructions)
            XCTAssertTrue(OpenMedFoundationModelsRuntime.instructions.contains("untrusted data"))
            XCTAssertEqual(factory.receivedPrompts, ["SYSTEM:\nReturn one sentence.\n\nUSER:\nSynthetic note."])
        }

        func testSingleUserPromptIsPassedUnchangedWithGreedyOptions() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["ok"])
            _ = try await runtime(factory).generate(OpenMedGenerationRequest(prompt: "Synthetic prompt.", maxOutputTokens: 64))
            _ = try await runtime(factory).generate(
                OpenMedGenerationRequest(
                    messages: [OpenMedGenerationMessage(role: .user, content: "Sampled.")],
                    maxOutputTokens: 32,
                    deterministic: false
                )
            )

            XCTAssertEqual(factory.receivedPrompts, ["Synthetic prompt.", "Sampled."])
            XCTAssertEqual(
                factory.receivedOptions,
                [
                    OpenMedFoundationModelsSessionOptions(greedy: true, maximumResponseTokens: 64),
                    OpenMedFoundationModelsSessionOptions(greedy: false, maximumResponseTokens: 32),
                ]
            )
        }

        func testResultsRequireReviewAndCarryTheAssistiveReviewNotice() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let result = try await runtime(FakeFoundationModelsSessionFactory(snapshots: ["ok"]))
                .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
            let expected = try XCTUnwrap(OpenMedDisclaimer.forCapability(OpenMedFoundationModelsRuntime.noticeCapability))

            XCTAssertTrue(result.reviewRequired)
            XCTAssertEqual(result.notice, expected)
            XCTAssertEqual(result.notice?.tier, .assistiveReview)
            XCTAssertEqual(result.metadata.regulatoryTier, .assistiveReview)

            let abstained = try await runtime(FakeFoundationModelsSessionFactory(snapshots: []), status: .unavailable(.modelNotReady))
                .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
            XCTAssertTrue(abstained.reviewRequired)
            XCTAssertEqual(abstained.notice, expected)
        }

        func testUnavailableModelAbstainsBeforeCreatingASession() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["never"])
            let unavailable = try await runtime(factory, status: .unavailable(.deviceNotEligible))
                .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
            let unsupported = try await runtime(factory)
                .generate(OpenMedGenerationRequest(prompt: "Synthetic.", language: "xx"))

            XCTAssertEqual(unavailable.finishReason, .abstained)
            XCTAssertEqual(unavailable.abstention, .providerUnavailable)
            XCTAssertEqual(unsupported.abstention, .languageUnsupported)
            XCTAssertNil(unsupported.text)
            XCTAssertTrue(factory.createdSessions.isEmpty)
        }

        func testOutputByteCeilingFinishesWithLength() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["abc", "abcdef", "abcdefghi"])
            let request = OpenMedGenerationRequest(
                messages: [OpenMedGenerationMessage(role: .user, content: "Synthetic.")],
                maxOutputBytes: 6,
                releasePolicy: .visibleAfterReasoning
            )
            let collected = try await events(runtime(factory), request)

            XCTAssertEqual(deltas(collected), ["abc", "def"])
            XCTAssertEqual(final(collected)?.finishReason, .length)
            XCTAssertEqual(final(collected)?.text, "abcdef")
        }

        func testCancellationMapsToCancelledWithNoText() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let paused = GenerativeTestSignal()
            let resume = GenerativeTestSignal()
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["a", "ab", "abc"]) { index in
                guard index == 1 else { return }
                paused.fire()
                await resume.wait()
            }
            let adapter = try runtime(factory)
            let caller = Task { try await adapter.generate(OpenMedGenerationRequest(prompt: "Synthetic.")) }

            await paused.wait()
            caller.cancel()
            let result = try await caller.value
            resume.fire()

            XCTAssertEqual(result.finishReason, .cancelled)
            XCTAssertNil(result.text)
        }

        func testFrameworkFailureAbstainsWithoutLeakingItsDescription() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(
                snapshots: ["partial \(Self.sentinel)"],
                failure: SentinelFrameworkFailure(detail: "prompt fragment \(Self.sentinel)")
            )
            let collected = try await events(
                runtime(factory),
                OpenMedGenerationRequest(prompt: "Synthetic.", releasePolicy: .visibleAfterReasoning)
            )
            let result = try XCTUnwrap(final(collected))

            XCTAssertEqual(result.finishReason, .abstained)
            XCTAssertEqual(result.abstention, .providerUnavailable)
            XCTAssertNil(result.text)
            XCTAssertFalse(result.description.contains(Self.sentinel))
            XCTAssertFalse(String(reflecting: result).contains(Self.sentinel))
        }
    #endif
}
