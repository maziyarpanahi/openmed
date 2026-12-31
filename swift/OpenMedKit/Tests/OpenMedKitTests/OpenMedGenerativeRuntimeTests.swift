import Foundation
import XCTest

@testable import OpenMedKit

/// A one-shot signal tests can await, for pausing a fake runtime mid-stream.
final class GenerativeTestSignal: @unchecked Sendable {
    private let stream: AsyncStream<Void>
    private let continuation: AsyncStream<Void>.Continuation

    init() {
        (stream, continuation) = AsyncStream<Void>.makeStream()
    }

    func fire() {
        continuation.yield()
        continuation.finish()
    }

    func wait() async {
        var iterator = stream.makeAsyncIterator()
        _ = await iterator.next()
    }
}

final class OpenMedGenerativeRuntimeTests: XCTestCase {
    private static let sentinel = "OMKSENTINEL7Q4Z"

    private func collect(
        _ runtime: some OpenMedGenerativeRuntime,
        _ request: OpenMedGenerationRequest
    ) async throws -> [OpenMedGenerationEvent] {
        var events: [OpenMedGenerationEvent] = []
        for try await event in runtime.stream(request) {
            events.append(event)
        }
        return events
    }

    private func finalResult(_ events: [OpenMedGenerationEvent]) -> OpenMedGenerationResult? {
        guard case .final(let result) = events.last else { return nil }
        return result
    }

    private func deltas(_ events: [OpenMedGenerationEvent]) -> [String] {
        events.compactMap { event in
            if case .delta(let text) = event { return text }
            return nil
        }
    }

    // MARK: - Vocabulary

    func testFinishReasonRawValuesEqualPythonNames() {
        XCTAssertEqual(
            OpenMedGenerationFinishReason.allCases.map(\.rawValue),
            ["stop", "length", "cancelled", "deadline_exceeded", "budget_exceeded", "abstained"]
        )
    }

    func testReleasePolicyRawValuesEqualPythonNames() {
        XCTAssertEqual(
            OpenMedGenerationReleasePolicy.allCases.map(\.rawValue),
            ["hold_until_validated", "visible_after_reasoning"]
        )
    }

    func testAbstentionUsesTheSharedReasonVocabulary() {
        let metadata = OpenMedGenerativeRuntimeMetadata(runtimeID: "openmed.fake", modelID: "fake")
        let result = OpenMedGenerationResult.abstained(.contextExceeded, metadata: metadata)
        XCTAssertEqual(result.abstention?.rawValue, "context_exceeded")
        XCTAssertEqual(result.abstention?.isGenerative, true)
        XCTAssertNoThrow(try MultimodalAbstentionRecord(stage: .inference, reason: XCTUnwrap(result.abstention)))
    }

    func testMetadataIsAlwaysLocalOnly() {
        let metadata = OpenMedGenerativeRuntimeMetadata(runtimeID: "openmed.fake", modelID: "fake")
        XCTAssertTrue(metadata.localOnly)
        XCTAssertFalse(metadata.requiresNetwork)
        XCTAssertEqual(metadata.regulatoryTier, .assistiveReview)
    }

    // MARK: - Release policies

    func testHoldUntilValidatedReleasesNoPartialTextBeforeFinal() async throws {
        let runtime = OpenMedFakeGenerativeRuntime(chunks: [#"{"answer":"#, #""ok"}"#])
        let events = try await collect(
            runtime,
            OpenMedGenerationRequest(prompt: "structured", releasePolicy: .holdUntilValidated)
        )

        XCTAssertEqual(events.count, 1)
        XCTAssertTrue(deltas(events).isEmpty)
        let result = try XCTUnwrap(finalResult(events))
        XCTAssertEqual(result.finishReason, .stop)
        XCTAssertEqual(result.text, #"{"answer":"ok"}"#)
        XCTAssertEqual(result.outputTokenCount, 2)
        XCTAssertTrue(result.reviewRequired)
    }

    func testVisibleAfterReasoningStreamsDeltasThenOneFinal() async throws {
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["Synthetic ", "answer."])
        let events = try await collect(
            runtime,
            OpenMedGenerationRequest(prompt: "chat", releasePolicy: .visibleAfterReasoning)
        )

        XCTAssertEqual(deltas(events), ["Synthetic ", "answer."])
        XCTAssertEqual(events.count, 3)
        XCTAssertEqual(finalResult(events)?.text, "Synthetic answer.")
    }

    func testOutputByteCeilingStopsWithLength() async throws {
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["ab", "cd", "ef"])
        let request = OpenMedGenerationRequest(
            messages: [OpenMedGenerationMessage(role: .user, content: "bounded")],
            maxOutputBytes: 4,
            releasePolicy: .visibleAfterReasoning
        )
        let events = try await collect(runtime, request)

        XCTAssertEqual(deltas(events), ["ab", "cd"])
        XCTAssertEqual(finalResult(events)?.finishReason, .length)
        XCTAssertEqual(finalResult(events)?.text, "abcd")
    }

    func testOutputTokenCeilingStopsWithLength() async throws {
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["a", "b", "c"])
        let result = try await runtime.generate(OpenMedGenerationRequest(prompt: "bounded", maxOutputTokens: 2))

        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.text, "ab")
        XCTAssertEqual(result.outputTokenCount, 2)
    }

    // MARK: - Cancellation

    func testCancelledMidStreamEndsWithCancelledAndEmitsNothingAfter() async throws {
        let paused = GenerativeTestSignal()
        let resume = GenerativeTestSignal()
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["first ", "second ", "third"]) { index in
            guard index == 1 else { return }
            paused.fire()
            await resume.wait()
        }
        let request = OpenMedGenerationRequest(prompt: "chat", releasePolicy: .visibleAfterReasoning)
        let consumer = Task { () -> [OpenMedGenerationEvent] in
            var events: [OpenMedGenerationEvent] = []
            for try await event in runtime.stream(request) {
                events.append(event)
                if case .delta = event {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
            return events
        }

        await paused.wait()
        let events = try await consumer.value
        resume.fire()

        XCTAssertEqual(deltas(events), ["first "])
        XCTAssertEqual(events.count, 2)
        let result = try XCTUnwrap(finalResult(events))
        XCTAssertEqual(result.finishReason, .cancelled)
        XCTAssertNil(result.text)
        XCTAssertEqual(result.outputTokenCount, 0)
    }

    func testCancelledHeldStreamReleasesNoText() async throws {
        let paused = GenerativeTestSignal()
        let resume = GenerativeTestSignal()
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["{", "}", "\n"]) { index in
            guard index == 2 else { return }
            paused.fire()
            await resume.wait()
        }
        let consumer = Task { () -> [OpenMedGenerationEvent] in
            var events: [OpenMedGenerationEvent] = []
            for try await event in runtime.stream(OpenMedGenerationRequest(prompt: "structured")) {
                events.append(event)
            }
            return events
        }

        await paused.wait()
        consumer.cancel()
        let events = try await consumer.value
        resume.fire()

        XCTAssertEqual(events.count, 1)
        XCTAssertTrue(deltas(events).isEmpty)
        XCTAssertEqual(finalResult(events)?.finishReason, .cancelled)
        XCTAssertNil(finalResult(events)?.text)
    }

    func testGenerateMapsTaskCancellationToCancelledResult() async throws {
        let paused = GenerativeTestSignal()
        let resume = GenerativeTestSignal()
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["a", "b"]) { index in
            guard index == 1 else { return }
            paused.fire()
            await resume.wait()
        }
        let caller = Task { try await runtime.generate(OpenMedGenerationRequest(prompt: "cancel me")) }

        await paused.wait()
        caller.cancel()
        let result = try await caller.value
        resume.fire()

        XCTAssertEqual(result.finishReason, .cancelled)
        XCTAssertNil(result.text)
        XCTAssertEqual(runtime.streamCallCount, 1)
    }

    // MARK: - Abstention and failure

    func testAbstentionCarriesCodeAndNoText() async throws {
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["unused"], ending: .abstain(.policyRefused))
        let result = try await runtime.generate(OpenMedGenerationRequest(prompt: "refuse"))

        XCTAssertEqual(result.finishReason, .abstained)
        XCTAssertEqual(result.abstention, .policyRefused)
        XCTAssertNil(result.text)
        XCTAssertNil(result.outputDigest)
        XCTAssertEqual(result.outputTokenCount, 0)
    }

    func testRuntimeFailurePropagatesTypedError() async {
        let runtime = OpenMedFakeGenerativeRuntime(
            chunks: ["a"],
            ending: .fail(OpenMedGenerativeRuntimeError.invalidResult)
        )
        do {
            _ = try await runtime.generate(OpenMedGenerationRequest(prompt: "fail"))
            XCTFail("a failing runtime must throw")
        } catch {
            XCTAssertEqual(error as? OpenMedGenerativeRuntimeError, .invalidResult)
        }
    }

    func testResultInvariantsRejectContradictions() {
        let metadata = OpenMedGenerativeRuntimeMetadata(runtimeID: "openmed.fake", modelID: "fake")
        XCTAssertThrowsError(try OpenMedGenerationResult(text: nil, finishReason: .stop, metadata: metadata))
        XCTAssertThrowsError(
            try OpenMedGenerationResult(text: "x", finishReason: .abstained, abstention: .policyRefused, metadata: metadata)
        )
        XCTAssertThrowsError(try OpenMedGenerationResult(text: nil, finishReason: .abstained, metadata: metadata))
        XCTAssertThrowsError(
            try OpenMedGenerationResult(text: "x", finishReason: .stop, abstention: .resourceLimit, metadata: metadata)
        )
        XCTAssertThrowsError(try OpenMedGenerationResult(text: "partial", finishReason: .cancelled, metadata: metadata))
        XCTAssertThrowsError(
            try OpenMedGenerationResult(text: "x", finishReason: .stop, outputTokenCount: -1, metadata: metadata)
        )
        XCTAssertEqual(OpenMedGenerationResult.stopped(.deadlineExceeded, metadata: metadata).finishReason, .deadlineExceeded)
        XCTAssertEqual(OpenMedGenerationResult.stopped(.stop, metadata: metadata).finishReason, .cancelled)
    }

    func testReleaseHookDefaultsAndFakeRecordsIt() async {
        struct Minimal: OpenMedGenerativeRuntime {
            let metadata = OpenMedGenerativeRuntimeMetadata(runtimeID: "openmed.minimal", modelID: "none")
            func stream(_ request: OpenMedGenerationRequest) -> AsyncThrowingStream<OpenMedGenerationEvent, Error> {
                AsyncThrowingStream { $0.finish() }
            }
        }
        await Minimal().release()
        do {
            _ = try await Minimal().generate(OpenMedGenerationRequest(prompt: "no final"))
            XCTFail("a stream without a final event must throw")
        } catch {
            XCTAssertEqual(error as? OpenMedGenerativeRuntimeError, .missingFinalEvent)
        }

        let fake = OpenMedFakeGenerativeRuntime(chunks: [])
        await fake.release()
        XCTAssertEqual(fake.releaseCallCount, 1)
    }

    // MARK: - Value-free renderings

    func testDescriptionsOmitPromptAndOutputText() async throws {
        let sentinel = Self.sentinel
        let request = OpenMedGenerationRequest(
            messages: [
                OpenMedGenerationMessage(role: .system, content: "system \(sentinel)"),
                OpenMedGenerationMessage(role: .user, content: "user \(sentinel)"),
            ],
            stop: ["stop \(sentinel)"],
            releasePolicy: .visibleAfterReasoning,
            language: "en"
        )
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["generated \(sentinel)"])
        let events = try await collect(runtime, request)
        let result = try XCTUnwrap(finalResult(events))
        XCTAssertEqual(result.text, "generated \(sentinel)")

        var renderings: [String] = []
        func render(_ value: Any) {
            renderings.append(String(describing: value))
            renderings.append(String(reflecting: value))
            var dumped = ""
            dump(value, to: &dumped)
            renderings.append(dumped)
        }
        render(request)
        for message in request.messages { render(message) }
        render(result)
        for event in events { render(event) }
        renderings.append(result.metadata.description)

        for rendering in renderings {
            XCTAssertFalse(rendering.contains(sentinel), "rendering leaked protected text: \(rendering.count) chars")
        }
        XCTAssertTrue(result.description.contains("output_sha256: "))
        XCTAssertTrue(request.description.contains("release_policy: visible_after_reasoning"))
    }
}
