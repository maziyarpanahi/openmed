#if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(MLXNN) && canImport(Tokenizers) && !os(watchOS) && !os(visionOS)
    import Foundation
    import XCTest

    @testable import OpenMedKit

    /// Replays scripted Maple output without MLX, which cannot run in the
    /// SwiftPM command-line test bundle.
    final class FakeMapleGenerator: OpenMedMapleTextGenerating, @unchecked Sendable {
        private let lock = NSLock()
        private let chunks: [String]
        private let completion: OpenMedMapleGenerationChunk?
        private let beforeChunk: (@Sendable (Int) async -> Void)?
        private var calls: [(messages: [OpenMedMapleMessage], maximumTokens: Int)] = []

        init(
            chunks: [String],
            completion: OpenMedMapleGenerationChunk? = nil,
            beforeChunk: (@Sendable (Int) async -> Void)? = nil
        ) {
            self.chunks = chunks
            self.completion = completion
            self.beforeChunk = beforeChunk
        }

        var clearsRuntimeMemoryOnUnload: Bool { false }
        var callCount: Int { lock.withLock { calls.count } }
        var lastMessages: [OpenMedMapleMessage]? { lock.withLock { calls.last?.messages } }
        var lastMaximumTokens: Int? { lock.withLock { calls.last?.maximumTokens } }

        func mapleGeneration(
            messages: [OpenMedMapleMessage],
            maximumTokens: Int
        ) async throws -> AsyncStream<OpenMedMapleGenerationChunk> {
            lock.withLock { calls.append((messages, maximumTokens)) }
            let chunks = chunks
            let completion = completion
            let beforeChunk = beforeChunk
            return AsyncStream { continuation in
                let task = Task {
                    for (index, chunk) in chunks.enumerated() {
                        await beforeChunk?(index)
                        guard !Task.isCancelled else { break }
                        continuation.yield(.text(chunk))
                        await Task.yield()
                    }
                    if let completion, !Task.isCancelled { continuation.yield(completion) }
                    continuation.finish()
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        }
    }

    extension OpenMedMapleTests {
        private static let document = "Synthetic note: asthma treated with albuterol."

        private func events(
            _ stream: AsyncThrowingStream<OpenMedGenerationEvent, Error>
        ) async throws -> [OpenMedGenerationEvent] {
            var collected: [OpenMedGenerationEvent] = []
            for try await event in stream {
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

        private func final(_ events: [OpenMedGenerationEvent]) throws -> OpenMedGenerationResult {
            let result: OpenMedGenerationResult? = {
                guard case .final(let result) = events.last else { return nil }
                return result
            }()
            return try XCTUnwrap(result, "stream ended without a final event")
        }

        func testMapleStructuredTaskEmitsNoDeltaBeforeValidation() async throws {
            let generator = FakeMapleGenerator(
                chunks: ["private scratch", "</think>", #"{"entities":[{"label":"condition","#, #""text":"asthma"}]}"#],
                completion: .completed(promptTokens: 40, outputTokens: 12, reachedTokenLimit: false)
            )
            let runtime = OpenMedMaple(container: generator)
            let request = OpenMedMapleRequest(task: .entityExtraction, document: Self.document, entityLabels: ["condition"])
            let collected = try await events(runtime.stream(request))
            let result = try final(collected)

            XCTAssertEqual(OpenMedMaple.releasePolicy(for: .entityExtraction), .holdUntilValidated)
            XCTAssertTrue(deltas(collected).isEmpty)
            XCTAssertEqual(collected.count, 1)
            XCTAssertEqual(result.finishReason, .stop)
            XCTAssertEqual(result.text, #"{"entities":[{"end":22,"label":"condition","start":16,"text":"asthma"}]}"#)
            XCTAssertEqual(result.promptTokenCount, 40)
            XCTAssertEqual(result.outputTokenCount, 12)
            XCTAssertTrue(result.reviewRequired)
            XCTAssertEqual(result.notice?.tier, .assistiveReview)
        }

        func testMapleChatStreamsOnlyFinalAnswerText() async throws {
            let generator = FakeMapleGenerator(chunks: ["private scratch</thi", "nk>\nSynthetic ", "answer."])
            let runtime = OpenMedMaple(container: generator)
            let collected = try await events(
                runtime.stream(OpenMedMapleRequest(task: .chat, document: Self.document, question: "What is noted?"))
            )

            XCTAssertEqual(OpenMedMaple.releasePolicy(for: .chat), .visibleAfterReasoning)
            XCTAssertEqual(deltas(collected), ["Synthetic ", "answer."])
            XCTAssertFalse(deltas(collected).joined().contains("private"))
            XCTAssertEqual(try final(collected).text, "Synthetic answer.")
        }

        func testMapleCancellationThroughInjectedContainerYieldsCancelled() async throws {
            let paused = GenerativeTestSignal()
            let resume = GenerativeTestSignal()
            let generator = FakeMapleGenerator(chunks: ["</think>", "Synthetic ", "answer."]) { index in
                guard index == 1 else { return }
                paused.fire()
                await resume.wait()
            }
            let runtime = OpenMedMaple(container: generator)
            let caller = Task {
                try await runtime.generate(OpenMedGenerationRequest(prompt: "Synthetic prompt."))
            }

            await paused.wait()
            caller.cancel()
            let result = try await caller.value
            resume.fire()

            XCTAssertEqual(result.finishReason, .cancelled)
            XCTAssertNil(result.text)
        }

        func testMapleGenericRequestUsesTheFixedPolicyAndOneUserPrompt() async throws {
            let generator = FakeMapleGenerator(chunks: ["</think>Synthetic summary."])
            let runtime = OpenMedMaple(container: generator)
            let request = OpenMedGenerationRequest(
                messages: [
                    OpenMedGenerationMessage(role: .system, content: "Answer briefly."),
                    OpenMedGenerationMessage(role: .user, content: "Synthetic note."),
                ],
                maxOutputTokens: 8_192
            )
            let result = try await runtime.generate(request)

            XCTAssertEqual(result.text, "Synthetic summary.")
            XCTAssertEqual(generator.lastMaximumTokens, 4_096)
            XCTAssertEqual(generator.lastMessages?.map(\.role), [.system, .user])
            XCTAssertEqual(generator.lastMessages?.first?.content, OpenMedMaplePrompt.systemPolicy)
            XCTAssertEqual(generator.lastMessages?.last?.content, "SYSTEM:\nAnswer briefly.\n\nUSER:\nSynthetic note.")
        }

        func testMapleUnparseableStructuredOutputAbstains() async throws {
            let runtime = OpenMedMaple(container: FakeMapleGenerator(chunks: ["</think>no structured output"]))
            let result = try final(
                try await events(runtime.stream(OpenMedMapleRequest(task: .deidentify, document: Self.document)))
            )

            XCTAssertEqual(result.finishReason, .abstained)
            XCTAssertEqual(result.abstention, .schemaViolation)
            XCTAssertNil(result.text)
        }

        func testMapleTokenLimitFinishesWithLength() async throws {
            let generator = FakeMapleGenerator(
                chunks: ["</think>Synthetic partial"],
                completion: .completed(promptTokens: 30, outputTokens: 64, reachedTokenLimit: true)
            )
            let result = try await OpenMedMaple(container: generator)
                .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 32))

            XCTAssertEqual(result.finishReason, .length)
            XCTAssertEqual(result.text, "Synthetic partial")
            XCTAssertEqual(result.outputTokenCount, 32, "reported counts never exceed the request ceiling")
        }

        func testMapleReleaseUnloadsAndLaterRequestsAbstain() async throws {
            let generator = FakeMapleGenerator(chunks: ["</think>never"])
            let runtime = OpenMedMaple(container: generator)
            await runtime.release()
            let afterRelease = try await runtime.generate(OpenMedGenerationRequest(prompt: "Synthetic."))
            let neverLoaded = try await OpenMedMaple(container: nil).generate(OpenMedGenerationRequest(prompt: "Synthetic."))

            XCTAssertEqual(afterRelease.abstention, .providerUnavailable)
            XCTAssertEqual(neverLoaded.abstention, .providerUnavailable)
            XCTAssertEqual(generator.callCount, 0)
        }

        func testMapleCompleteWrapperKeepsItsCallbackBehavior() async throws {
            let generator = FakeMapleGenerator(chunks: ["private</think>", "\nDocument evidence ", "is limited."])
            let runtime = OpenMedMaple(container: generator)
            let received = ChunkRecorder()
            let response = try await runtime.complete(
                OpenMedMapleRequest(task: .chat, document: "[NAME]"),
                onFinalAnswerChunk: { chunk in received.append(chunk) }
            )
            let structured = try await OpenMedMaple(
                container: FakeMapleGenerator(chunks: [#"</think>{"entities":[{"label":"condition","text":"asthma"}]}"#])
            )
            .complete(
                OpenMedMapleRequest(task: .entityExtraction, document: Self.document, entityLabels: ["condition"]),
                onFinalAnswerChunk: { chunk in received.append("structured:\(chunk)") }
            )

            XCTAssertEqual(response.answer, "Document evidence is limited.")
            XCTAssertEqual(received.values, ["Document evidence ", "is limited."])
            XCTAssertEqual(structured.entities.map(\.text), ["asthma"])
        }

        func testMapleMetadataDescribesThePinnedLocalModel() {
            let metadata = OpenMedMaple(container: nil).metadata

            XCTAssertEqual(metadata.runtimeID, "openmed.maple")
            XCTAssertEqual(metadata.modelID, OpenMedMaple.repositoryID)
            XCTAssertEqual(metadata.modelRevision, OpenMedMaple.pinnedRevision)
            XCTAssertEqual(metadata.estimatedMemoryBytes, OpenMedMaple.estimatedDownloadBytes)
            XCTAssertEqual(metadata.regulatoryTier, .assistiveReview)
            XCTAssertTrue(metadata.localOnly)
            XCTAssertFalse(metadata.requiresNetwork)
        }
    }

    final class ChunkRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [String] = []

        func append(_ value: String) { lock.withLock { stored.append(value) } }
        var values: [String] { lock.withLock { stored } }
    }
#endif
