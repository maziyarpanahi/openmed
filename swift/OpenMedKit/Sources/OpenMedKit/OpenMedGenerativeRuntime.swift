import CryptoKit
import Foundation

// MARK: - Contract vocabulary

/// Why a generation ended.
///
/// Raw values equal the Python `FinishReason` names of the backend-neutral
/// generative contract, so a result reads the same on every platform.
public enum OpenMedGenerationFinishReason: String, Sendable, CaseIterable, Codable {
    /// The runtime reached a natural end or a stop sequence.
    case stop
    /// The runtime reached the output token or byte ceiling.
    case length
    /// The caller cancelled the run. No text is released.
    case cancelled
    /// The run exceeded its deadline. No text is released.
    case deadlineExceeded = "deadline_exceeded"
    /// A memory, thermal or time budget refused or stopped the run. No text is released.
    case budgetExceeded = "budget_exceeded"
    /// The runtime declined to answer and gave a controlled abstention code.
    case abstained
}

/// When streamed text may reach the caller.
///
/// Raw values equal the Python `ReleasePolicy` names.
public enum OpenMedGenerationReleasePolicy: String, Sendable, CaseIterable, Codable {
    /// Structured tasks: no partial text is released. The only text is in the
    /// final result, after the runtime validated it.
    case holdUntilValidated = "hold_until_validated"
    /// Chat and reasoning: text the runtime marks visible (for example after a
    /// private reasoning segment ends) streams as `delta` events.
    case visibleAfterReasoning = "visible_after_reasoning"
}

/// Value-free failures of the generative runtime contract.
///
/// The raw value is the code; no case carries prompt, source or generated text.
public enum OpenMedGenerativeRuntimeError: String, Error, LocalizedError, Sendable, CaseIterable {
    /// A result broke the contract's invariants, for example an abstention with text.
    case invalidResult = "generation_result_invalid"
    /// A result exceeded the request's output token or byte ceiling.
    case outputLimitExceeded = "generation_output_limit_exceeded"
    /// A stream ended without a final event.
    case missingFinalEvent = "generation_missing_final_event"

    public var errorDescription: String? { rawValue }
}

// MARK: - Request

/// One role-tagged message of a generation request.
///
/// `content` is protected: `description`, `debugDescription` and reflection
/// print the role and size only.
public struct OpenMedGenerationMessage: Sendable, Equatable, CustomStringConvertible,
    CustomDebugStringConvertible, CustomReflectable
{
    /// The author of a message.
    public enum Role: String, Sendable, CaseIterable, Codable {
        case system
        case user
        case assistant
    }

    /// The author of this message.
    public let role: Role
    /// Protected message text. Never log it.
    public let content: String

    /// Creates a message.
    ///
    /// - Parameters:
    ///   - role: The author of the message.
    ///   - content: Protected message text.
    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }

    public var description: String {
        "OpenMedGenerationMessage(role: \(role.rawValue), content: <protected \(content.utf8.count) bytes>)"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(self, children: ["role": role.rawValue], displayStyle: .struct)
    }
}

/// A backend-neutral generation request with protected content.
///
/// Mirrors the Python `GenerationRequest`. `messages` and `stop` are protected:
/// `description`, `debugDescription` and reflection print only counts, limits
/// and policy codes.
public struct OpenMedGenerationRequest: Sendable, Equatable, CustomStringConvertible,
    CustomDebugStringConvertible, CustomReflectable
{
    /// The default output token ceiling.
    public static let defaultMaxOutputTokens = 512
    /// The default output byte ceiling (UTF-8).
    public static let defaultMaxOutputBytes = 65_536

    /// Protected messages in order. Source text inside them is untrusted data.
    public let messages: [OpenMedGenerationMessage]
    /// Output token ceiling, at least 1.
    public let maxOutputTokens: Int
    /// Output byte ceiling in UTF-8 bytes, at least 1.
    public let maxOutputBytes: Int
    /// Optional sampling seed for runtimes that support seeded sampling.
    public let seed: UInt64?
    /// Protected stop sequences.
    public let stop: [String]
    /// Whether the runtime must decode greedily where its API allows it.
    public let deterministic: Bool
    /// When streamed text may reach the caller.
    public let releasePolicy: OpenMedGenerationReleasePolicy
    /// BCP 47 language of the source text (for example `en` or `fr-CA`), or
    /// `nil` when the caller does not know it.
    public let language: String?

    /// Creates a request from role-tagged messages.
    ///
    /// Ceilings below 1 are raised to 1.
    ///
    /// - Parameters:
    ///   - messages: Protected messages in order.
    ///   - maxOutputTokens: Output token ceiling.
    ///   - maxOutputBytes: Output byte ceiling in UTF-8 bytes.
    ///   - seed: Optional sampling seed.
    ///   - stop: Protected stop sequences.
    ///   - deterministic: Whether to decode greedily where possible.
    ///   - releasePolicy: When streamed text may reach the caller. Structured
    ///     tasks should keep the default, ``OpenMedGenerationReleasePolicy/holdUntilValidated``.
    ///   - language: BCP 47 language of the source text, if known.
    public init(
        messages: [OpenMedGenerationMessage],
        maxOutputTokens: Int = OpenMedGenerationRequest.defaultMaxOutputTokens,
        maxOutputBytes: Int = OpenMedGenerationRequest.defaultMaxOutputBytes,
        seed: UInt64? = nil,
        stop: [String] = [],
        deterministic: Bool = true,
        releasePolicy: OpenMedGenerationReleasePolicy = .holdUntilValidated,
        language: String? = nil
    ) {
        self.messages = messages
        self.maxOutputTokens = max(1, maxOutputTokens)
        self.maxOutputBytes = max(1, maxOutputBytes)
        self.seed = seed
        self.stop = stop
        self.deterministic = deterministic
        self.releasePolicy = releasePolicy
        self.language = language
    }

    /// Creates a single-turn request from a protected user prompt.
    ///
    /// - Parameters:
    ///   - prompt: Protected user prompt.
    ///   - maxOutputTokens: Output token ceiling.
    ///   - releasePolicy: When streamed text may reach the caller.
    ///   - language: BCP 47 language of the source text, if known.
    public init(
        prompt: String,
        maxOutputTokens: Int = OpenMedGenerationRequest.defaultMaxOutputTokens,
        releasePolicy: OpenMedGenerationReleasePolicy = .holdUntilValidated,
        language: String? = nil
    ) {
        self.init(
            messages: [OpenMedGenerationMessage(role: .user, content: prompt)],
            maxOutputTokens: maxOutputTokens,
            releasePolicy: releasePolicy,
            language: language
        )
    }

    /// Total UTF-8 size of all message contents. A count, safe to log.
    public var promptByteCount: Int {
        messages.reduce(0) { $0 + $1.content.utf8.count }
    }

    /// A copy with a different output token ceiling (at least 1).
    func withMaxOutputTokens(_ maxOutputTokens: Int) -> OpenMedGenerationRequest {
        OpenMedGenerationRequest(
            messages: messages,
            maxOutputTokens: maxOutputTokens,
            maxOutputBytes: maxOutputBytes,
            seed: seed,
            stop: stop,
            deterministic: deterministic,
            releasePolicy: releasePolicy,
            language: language
        )
    }

    /// The messages as one prompt for runtimes with fixed instructions. A
    /// single user message is returned unchanged; otherwise each message is
    /// labelled with its role, so caller system text stays inside the prompt.
    var renderedPrompt: String {
        if messages.count == 1, let only = messages.first, only.role == .user {
            return only.content
        }
        return messages.map { "\($0.role.rawValue.uppercased()):\n\($0.content)" }.joined(separator: "\n\n")
    }

    public var description: String {
        "OpenMedGenerationRequest(messages: \(messages.count), prompt_bytes: \(promptByteCount), "
            + "max_output_tokens: \(maxOutputTokens), max_output_bytes: \(maxOutputBytes), "
            + "stop_sequences: \(stop.count), deterministic: \(deterministic), "
            + "release_policy: \(releasePolicy.rawValue))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "messages": messages.count,
                "maxOutputTokens": maxOutputTokens,
                "maxOutputBytes": maxOutputBytes,
                "deterministic": deterministic,
                "releasePolicy": releasePolicy.rawValue,
            ],
            displayStyle: .struct
        )
    }
}

// MARK: - Metadata and result

/// Value-free identity and limits of a local generative runtime.
///
/// Every OpenMedKit generative runtime is local: ``localOnly`` is always
/// `true` and ``requiresNetwork`` always `false`, as the Python
/// `GenerativeRuntimeMetadata` requires.
public struct OpenMedGenerativeRuntimeMetadata: Sendable, Equatable, CustomStringConvertible {
    /// Stable runtime identifier, for example `apple.foundation_models`.
    public let runtimeID: String
    /// Model identifier, for example a pinned repository ID.
    public let modelID: String
    /// Pinned model revision, when the runtime has one.
    public let modelRevision: String?
    /// Context window in tokens, when known.
    public let contextTokenLimit: Int?
    /// Conservative resident memory estimate in bytes, when known.
    public let estimatedMemoryBytes: Int64?
    /// Regulatory tier of the runtime's outputs. Generative text defaults to
    /// ``OpenMedRegulatoryTier/assistiveReview``.
    public let regulatoryTier: OpenMedRegulatoryTier

    /// Always `true`: OpenMedKit runtimes never fall back to a remote service.
    public var localOnly: Bool { true }
    /// Always `false`: no runtime needs the network to generate.
    public var requiresNetwork: Bool { false }

    /// Creates runtime metadata.
    ///
    /// - Parameters:
    ///   - runtimeID: Stable runtime identifier.
    ///   - modelID: Model identifier.
    ///   - modelRevision: Pinned model revision, if any.
    ///   - contextTokenLimit: Context window in tokens, if known.
    ///   - estimatedMemoryBytes: Resident memory estimate in bytes, if known.
    ///   - regulatoryTier: Regulatory tier of the outputs.
    public init(
        runtimeID: String,
        modelID: String,
        modelRevision: String? = nil,
        contextTokenLimit: Int? = nil,
        estimatedMemoryBytes: Int64? = nil,
        regulatoryTier: OpenMedRegulatoryTier = .assistiveReview
    ) {
        self.runtimeID = runtimeID
        self.modelID = modelID
        self.modelRevision = modelRevision
        self.contextTokenLimit = contextTokenLimit.map { max(1, $0) }
        self.estimatedMemoryBytes = estimatedMemoryBytes.map { max(0, $0) }
        self.regulatoryTier = regulatoryTier
    }

    public var description: String {
        "OpenMedGenerativeRuntimeMetadata(runtime: \(runtimeID), model: \(modelID), "
            + "tier: \(regulatoryTier.rawValue), local_only: true)"
    }
}

/// The final, protected outcome of one generative run.
///
/// Mirrors the Python `GenerationResult`. `text` is protected:
/// `description`, `debugDescription` and reflection print the finish reason,
/// counts and an output digest only. Every result requires human review
/// before any consequential use.
public struct OpenMedGenerationResult: Sendable, CustomStringConvertible,
    CustomDebugStringConvertible, CustomReflectable
{
    /// Protected generated text. `nil` for abstained, cancelled,
    /// deadline-exceeded and budget-exceeded runs.
    public let text: String?
    /// Why the run ended.
    public let finishReason: OpenMedGenerationFinishReason
    /// The shared abstention code (``MultimodalAbstentionReason``), set
    /// exactly when the run abstained.
    public let abstention: MultimodalAbstentionReason?
    /// Prompt tokens, when the runtime reports them.
    public let promptTokenCount: Int?
    /// Output tokens reported by the runtime; zero when no text was released.
    public let outputTokenCount: Int
    /// Identity and limits of the runtime that produced the result.
    public let metadata: OpenMedGenerativeRuntimeMetadata
    /// The notice a host must show with this result, when the runtime attaches one.
    public let notice: OpenMedDisclaimer?
    /// The value-free admission outcome, when the run went through
    /// ``OpenMedAdmittedGenerativeRuntime``.
    public private(set) var admission: OpenMedGenerativeAdmissionRecord?

    /// Always `true`: generated output never triggers a clinical action
    /// without an explicit review transition.
    public var reviewRequired: Bool { true }

    /// Lowercase SHA-256 hex digest of `text`, or `nil` without text. Safe to log.
    public var outputDigest: String? {
        text.map { SHA256.hash(data: Data($0.utf8)).map { String(format: "%02x", $0) }.joined() }
    }

    /// Creates a result and checks the contract's invariants.
    ///
    /// An abstained result carries an abstention code, no text and zero output
    /// tokens. `stop` and `length` results carry text. `cancelled`,
    /// `deadline_exceeded` and `budget_exceeded` results carry no text.
    ///
    /// - Parameters:
    ///   - text: Protected generated text.
    ///   - finishReason: Why the run ended.
    ///   - abstention: The abstention code; required exactly for `abstained`.
    ///   - promptTokenCount: Prompt tokens, if reported.
    ///   - outputTokenCount: Output tokens.
    ///   - metadata: The producing runtime.
    ///   - notice: The notice to show with the result.
    /// - Throws: ``OpenMedGenerativeRuntimeError/invalidResult`` when an invariant fails.
    public init(
        text: String?,
        finishReason: OpenMedGenerationFinishReason,
        abstention: MultimodalAbstentionReason? = nil,
        promptTokenCount: Int? = nil,
        outputTokenCount: Int = 0,
        metadata: OpenMedGenerativeRuntimeMetadata,
        notice: OpenMedDisclaimer? = nil
    ) throws {
        guard outputTokenCount >= 0, (promptTokenCount ?? 0) >= 0,
            (finishReason == .abstained) == (abstention != nil)
        else { throw OpenMedGenerativeRuntimeError.invalidResult }
        switch finishReason {
        case .stop, .length:
            guard text != nil else { throw OpenMedGenerativeRuntimeError.invalidResult }
        case .abstained, .cancelled, .deadlineExceeded, .budgetExceeded:
            guard text == nil, outputTokenCount == 0 else {
                throw OpenMedGenerativeRuntimeError.invalidResult
            }
        }
        self.text = text
        self.finishReason = finishReason
        self.abstention = abstention
        self.promptTokenCount = promptTokenCount
        self.outputTokenCount = outputTokenCount
        self.metadata = metadata
        self.notice = notice
    }

    private init(
        withoutTextFinishing finishReason: OpenMedGenerationFinishReason,
        abstention: MultimodalAbstentionReason?,
        promptTokenCount: Int?,
        metadata: OpenMedGenerativeRuntimeMetadata,
        notice: OpenMedDisclaimer?
    ) {
        self.text = nil
        self.finishReason = finishReason
        self.abstention = abstention
        self.promptTokenCount = promptTokenCount.map { max(0, $0) }
        self.outputTokenCount = 0
        self.metadata = metadata
        self.notice = notice
    }

    /// A copy of this result that carries an admission outcome.
    public func withAdmission(_ record: OpenMedGenerativeAdmissionRecord) -> OpenMedGenerationResult {
        var copy = self
        copy.admission = record
        return copy
    }

    /// A text-free abstention with a controlled code.
    ///
    /// - Parameters:
    ///   - code: Why the run declined to answer.
    ///   - metadata: The producing runtime.
    ///   - promptTokenCount: Prompt tokens, if known.
    ///   - notice: The notice to show with the result.
    public static func abstained(
        _ code: MultimodalAbstentionReason,
        metadata: OpenMedGenerativeRuntimeMetadata,
        promptTokenCount: Int? = nil,
        notice: OpenMedDisclaimer? = nil
    ) -> OpenMedGenerationResult {
        OpenMedGenerationResult(
            withoutTextFinishing: .abstained, abstention: code,
            promptTokenCount: promptTokenCount, metadata: metadata, notice: notice
        )
    }

    /// A text-free cancelled, deadline-exceeded or budget-exceeded result.
    ///
    /// - Parameters:
    ///   - reason: `cancelled`, `deadlineExceeded` or `budgetExceeded`. Any other
    ///     reason is recorded as `cancelled`.
    ///   - metadata: The producing runtime.
    ///   - notice: The notice to show with the result.
    public static func stopped(
        _ reason: OpenMedGenerationFinishReason,
        metadata: OpenMedGenerativeRuntimeMetadata,
        notice: OpenMedDisclaimer? = nil
    ) -> OpenMedGenerationResult {
        let textFree: OpenMedGenerationFinishReason =
            [.deadlineExceeded, .budgetExceeded].contains(reason) ? reason : .cancelled
        return OpenMedGenerationResult(
            withoutTextFinishing: textFree, abstention: nil,
            promptTokenCount: nil, metadata: metadata, notice: notice
        )
    }

    public var description: String {
        var fields = [
            "finish_reason: \(finishReason.rawValue)",
            "runtime: \(metadata.runtimeID)",
            "output_tokens: \(outputTokenCount)",
        ]
        if let abstention { fields.append("abstention: \(abstention.rawValue)") }
        if let promptTokenCount { fields.append("prompt_tokens: \(promptTokenCount)") }
        if let text { fields.append("output_bytes: \(text.utf8.count)") }
        if let outputDigest { fields.append("output_sha256: \(outputDigest)") }
        if let notice { fields.append("notice: \(notice.id)") }
        if let admission { fields.append("admission: \(admission.decision.rawValue)") }
        fields.append("review_required: true")
        return "OpenMedGenerationResult(\(fields.joined(separator: ", ")))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "finishReason": finishReason.rawValue,
                "abstention": abstention?.rawValue as Any,
                "outputTokenCount": outputTokenCount,
                "outputDigest": outputDigest as Any,
                "runtimeID": metadata.runtimeID,
                "admission": admission?.decision.rawValue as Any,
            ],
            displayStyle: .struct
        )
    }
}

/// One event of a generation stream.
///
/// A stream yields zero or more `delta` events and ends with exactly one
/// `final` event, after which it emits nothing. Under
/// ``OpenMedGenerationReleasePolicy/holdUntilValidated`` it yields no `delta`.
public enum OpenMedGenerationEvent: Sendable, CustomStringConvertible, CustomDebugStringConvertible,
    CustomReflectable
{
    /// Newly visible, protected text. Never log it.
    case delta(String)
    /// The final result. Nothing follows it.
    case final(OpenMedGenerationResult)

    public var description: String {
        switch self {
        case .delta(let text):
            return "OpenMedGenerationEvent.delta(<protected \(text.utf8.count) bytes>)"
        case .final(let result):
            return "OpenMedGenerationEvent.final(\(result.description))"
        }
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        switch self {
        case .delta(let text):
            return Mirror(self, children: ["deltaBytes": text.utf8.count], displayStyle: .enum)
        case .final(let result):
            return Mirror(self, children: ["final": result.description], displayStyle: .enum)
        }
    }
}

// MARK: - Protocol

/// A local generative runtime behind one backend-neutral contract.
///
/// Apps hold any conforming runtime (Apple Foundation Models, Maple MLX, a
/// caller-provided MLX or Core ML decoder) without switching on concrete
/// model types.
///
/// Contract rules every conformance follows:
///
/// - `stream(_:)` yields `delta` events only under
///   ``OpenMedGenerationReleasePolicy/visibleAfterReasoning`` and ends with
///   exactly one `final` event; nothing follows it.
/// - Cancelling the consuming task, or dropping the stream, cancels the run.
///   A consumer still listening receives a `final` event with finish reason
///   `cancelled` and no text; nothing follows it.
/// - Errors and descriptions are value-free; generated text appears only in
///   `delta` payloads and in ``OpenMedGenerationResult/text``.
/// - The runtime never downloads, logs or sends request content anywhere.
public protocol OpenMedGenerativeRuntime: Sendable {
    /// Identity and limits of this runtime.
    var metadata: OpenMedGenerativeRuntimeMetadata { get }

    /// Streams the events of one run.
    ///
    /// - Parameter request: The protected request.
    /// - Returns: A stream of `delta` events followed by one `final` event.
    func stream(_ request: OpenMedGenerationRequest) -> AsyncThrowingStream<OpenMedGenerationEvent, Error>

    /// Runs one request to completion and returns its final result.
    ///
    /// The default implementation consumes ``stream(_:)``. Task cancellation
    /// returns a `cancelled` result with no text instead of throwing.
    ///
    /// - Parameter request: The protected request.
    /// - Returns: The final result.
    func generate(_ request: OpenMedGenerationRequest) async throws -> OpenMedGenerationResult

    /// Releases model resources. Later requests may fail or reload. The
    /// default implementation does nothing.
    func release() async
}

extension OpenMedGenerativeRuntime {
    public func generate(_ request: OpenMedGenerationRequest) async throws -> OpenMedGenerationResult {
        var final: OpenMedGenerationResult?
        for try await event in stream(request) {
            if case .final(let result) = event { final = result }
        }
        if let final { return final }
        if Task.isCancelled { return .stopped(.cancelled, metadata: metadata) }
        throw OpenMedGenerativeRuntimeError.missingFinalEvent
    }

    public func release() async {}
}

// MARK: - Stream driver

/// Receives text from a runtime's producer for one request and applies the
/// release policy, the output byte ceiling and the single-final rule.
///
/// All yields happen under one lock, so no `delta` can follow the `final`
/// event, including the `cancelled` final sent when the consumer goes away.
final class OpenMedGenerationSink: @unchecked Sendable {
    private let lock = NSLock()
    private let continuation: AsyncThrowingStream<OpenMedGenerationEvent, Error>.Continuation
    private let request: OpenMedGenerationRequest
    private let metadata: OpenMedGenerativeRuntimeMetadata
    private var closed = false
    private var emittedBytes = 0
    private var limitReached = false

    init(
        continuation: AsyncThrowingStream<OpenMedGenerationEvent, Error>.Continuation,
        request: OpenMedGenerationRequest,
        metadata: OpenMedGenerativeRuntimeMetadata
    ) {
        self.continuation = continuation
        self.request = request
        self.metadata = metadata
    }

    /// Offers newly visible text. Returns `false` once the stream is closed or
    /// the byte ceiling is reached; the producer must stop generating then.
    ///
    /// Under ``OpenMedGenerationReleasePolicy/holdUntilValidated`` the text is
    /// counted but never yielded.
    @discardableResult
    func emit(_ text: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !closed, !limitReached else { return false }
        let bytes = text.utf8.count
        guard emittedBytes + bytes <= request.maxOutputBytes else {
            limitReached = true
            return false
        }
        emittedBytes += bytes
        if request.releasePolicy == .visibleAfterReasoning, !text.isEmpty {
            continuation.yield(.delta(text))
        }
        return true
    }

    /// Whether the byte ceiling stopped the producer.
    var reachedOutputLimit: Bool {
        lock.withLock { limitReached }
    }

    /// Whether the stream already ended.
    var isClosed: Bool {
        lock.withLock { closed }
    }

    func finish(_ result: OpenMedGenerationResult) {
        let checked: Result<OpenMedGenerationResult, Error>
        if let text = result.text,
            text.utf8.count > request.maxOutputBytes || result.outputTokenCount > request.maxOutputTokens
        {
            checked = .failure(OpenMedGenerativeRuntimeError.outputLimitExceeded)
        } else {
            checked = .success(result)
        }
        guard close(yielding: try? checked.get()) else { return }
        switch checked {
        case .success: continuation.finish()
        case .failure(let error): continuation.finish(throwing: error)
        }
    }

    func finishCancelled() {
        guard close(yielding: .stopped(.cancelled, metadata: metadata)) else { return }
        continuation.finish()
    }

    func fail(_ error: Error) {
        guard close(yielding: nil) else { return }
        continuation.finish(throwing: error)
    }

    /// Marks the stream closed and yields the final result atomically.
    /// Returns `false` when it was already closed.
    private func close(yielding result: OpenMedGenerationResult?) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return false }
        closed = true
        if let result { continuation.yield(.final(result)) }
        return true
    }
}

enum OpenMedGenerationStreamDriver {
    /// Builds a contract stream around a producer.
    ///
    /// The producer offers visible text through the sink and returns the final
    /// result. Task cancellation, a `CancellationError` or the consumer
    /// leaving ends the stream with a `cancelled` final event; other errors
    /// end it by throwing.
    static func stream(
        request: OpenMedGenerationRequest,
        metadata: OpenMedGenerativeRuntimeMetadata,
        produce: @escaping @Sendable (OpenMedGenerationSink) async throws -> OpenMedGenerationResult
    ) -> AsyncThrowingStream<OpenMedGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let sink = OpenMedGenerationSink(
                continuation: continuation, request: request, metadata: metadata
            )
            let task = Task {
                do {
                    let result = try await produce(sink)
                    if Task.isCancelled { sink.finishCancelled() } else { sink.finish(result) }
                } catch {
                    if Task.isCancelled || error is CancellationError {
                        sink.finishCancelled()
                    } else {
                        sink.fail(error)
                    }
                }
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination { sink.finishCancelled() }
                task.cancel()
            }
        }
    }
}

// MARK: - Fake runtime

/// A scripted, offline runtime for tests and previews.
///
/// It replays fixed chunks and never loads a model. `beforeChunk` runs before
/// each chunk with its index, so a test can pause or cancel mid-stream.
public final class OpenMedFakeGenerativeRuntime: OpenMedGenerativeRuntime, @unchecked Sendable {
    /// How the scripted run ends after its chunks.
    public enum Ending: Sendable {
        /// Ends with the given finish reason (`stop` or `length`) and the
        /// joined chunks as text.
        case finish(OpenMedGenerationFinishReason)
        /// Abstains with a controlled code and releases no text.
        case abstain(MultimodalAbstentionReason)
        /// Throws the given error.
        case fail(any Error)
    }

    public let metadata: OpenMedGenerativeRuntimeMetadata
    private let chunks: [String]
    private let ending: Ending
    private let beforeChunk: (@Sendable (Int) async -> Void)?
    private let lock = NSLock()
    private var streamCalls = 0
    private var releaseCalls = 0
    private var lastRequest: OpenMedGenerationRequest?

    /// Creates a scripted runtime.
    ///
    /// - Parameters:
    ///   - metadata: Metadata to report.
    ///   - chunks: Text chunks to replay in order.
    ///   - ending: How the run ends after the chunks.
    ///   - beforeChunk: Called before each chunk with its index.
    public init(
        metadata: OpenMedGenerativeRuntimeMetadata = OpenMedGenerativeRuntimeMetadata(
            runtimeID: "openmed.fake", modelID: "openmed.fake.scripted"
        ),
        chunks: [String],
        ending: Ending = .finish(.stop),
        beforeChunk: (@Sendable (Int) async -> Void)? = nil
    ) {
        self.metadata = metadata
        self.chunks = chunks
        self.ending = ending
        self.beforeChunk = beforeChunk
    }

    /// How many times ``stream(_:)`` was called.
    public var streamCallCount: Int {
        lock.withLock { streamCalls }
    }

    /// How many times ``release()`` was called.
    public var releaseCallCount: Int {
        lock.withLock { releaseCalls }
    }

    /// The most recent request, for assertions on limits and policy.
    public var lastReceivedRequest: OpenMedGenerationRequest? {
        lock.withLock { lastRequest }
    }

    public func stream(_ request: OpenMedGenerationRequest) -> AsyncThrowingStream<OpenMedGenerationEvent, Error> {
        lock.withLock {
            streamCalls += 1
            lastRequest = request
        }
        let chunks = chunks
        let ending = ending
        let beforeChunk = beforeChunk
        let metadata = metadata
        return OpenMedGenerationStreamDriver.stream(request: request, metadata: metadata) { sink in
            var text = ""
            var emitted = 0
            for (index, chunk) in chunks.enumerated() {
                await beforeChunk?(index)
                try Task.checkCancellation()
                guard emitted < request.maxOutputTokens, sink.emit(chunk) else { break }
                text += chunk
                emitted += 1
                await Task.yield()
            }
            try Task.checkCancellation()
            switch ending {
            case .abstain(let code):
                return .abstained(code, metadata: metadata)
            case .fail(let error):
                throw error
            case .finish(let reason):
                let truncated = emitted < chunks.count
                return try OpenMedGenerationResult(
                    text: text,
                    finishReason: truncated ? .length : reason,
                    outputTokenCount: emitted,
                    metadata: metadata
                )
            }
        }
    }

    public func release() async {
        lock.withLock { releaseCalls += 1 }
    }
}
