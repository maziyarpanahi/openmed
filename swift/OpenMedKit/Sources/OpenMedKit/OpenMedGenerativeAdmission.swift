import Foundation

#if os(iOS) || os(watchOS) || os(visionOS)
    import Darwin
#endif

/// Reads how much memory the process may still allocate.
public protocol OpenMedAvailableMemorySource: Sendable {
    /// Bytes the process may still allocate, or `nil` when unknown.
    func availableMemoryBytes() -> Int64?
}

/// The system memory source: `os_proc_available_memory()` on iOS, watchOS and
/// visionOS. macOS has no per-process limit, so it reports `nil` there.
public struct OpenMedSystemAvailableMemorySource: OpenMedAvailableMemorySource {
    public init() {}

    public func availableMemoryBytes() -> Int64? {
        #if os(iOS) || os(watchOS) || os(visionOS)
            let available = os_proc_available_memory()
            // Zero means the process is not under a memory limit.
            return available > 0 ? Int64(clamping: available) : nil
        #else
            return nil
        #endif
    }
}

/// Settings for admitting generative runs. No model or device qualification
/// is inferred; each value is explicit.
public struct OpenMedGenerativeAdmissionBudget: Sendable, Equatable {
    /// Which memory need is compared with available memory.
    public enum MemoryRequirement: Sendable, Equatable {
        /// The runtime's `metadata.estimatedMemoryBytes`; unknown estimates pass.
        case runtimeEstimate
        /// A fixed byte count.
        case bytes(Int64)
        /// No memory check (for a runtime whose model is already resident).
        case notChecked
    }

    /// The output token ceiling at `fair`, or `nil` to keep the request's.
    public let fairMaxOutputTokens: Int?
    /// The memory need checked before each run.
    public let memoryRequirement: MemoryRequirement
    /// Bytes kept free on top of the memory need.
    public let memoryHeadroomBytes: Int64

    /// Creates a budget.
    ///
    /// - Throws: ``OpenMedGenerativeAdmissionError/invalidBudget`` when a
    ///   ceiling is below 1 or a byte count is negative.
    public init(
        fairMaxOutputTokens: Int? = nil,
        memoryRequirement: MemoryRequirement = .runtimeEstimate,
        memoryHeadroomBytes: Int64 = 0
    ) throws {
        if let fairMaxOutputTokens, fairMaxOutputTokens < 1 { throw OpenMedGenerativeAdmissionError.invalidBudget }
        if case .bytes(let bytes) = memoryRequirement, bytes < 0 { throw OpenMedGenerativeAdmissionError.invalidBudget }
        guard memoryHeadroomBytes >= 0 else { throw OpenMedGenerativeAdmissionError.invalidBudget }
        self.fairMaxOutputTokens = fairMaxOutputTokens
        self.memoryRequirement = memoryRequirement
        self.memoryHeadroomBytes = memoryHeadroomBytes
    }

    /// No fair-state ceiling, the runtime's memory estimate, no headroom.
    public static let standard = OpenMedGenerativeAdmissionBudget(
        validatedFairMaxOutputTokens: nil,
        memoryRequirement: .runtimeEstimate,
        memoryHeadroomBytes: 0
    )

    private init(
        validatedFairMaxOutputTokens: Int?,
        memoryRequirement: MemoryRequirement,
        memoryHeadroomBytes: Int64
    ) {
        self.fairMaxOutputTokens = validatedFairMaxOutputTokens
        self.memoryRequirement = memoryRequirement
        self.memoryHeadroomBytes = memoryHeadroomBytes
    }
}

/// Refusals when configuring admission. The raw value is the code.
public enum OpenMedGenerativeAdmissionError: String, Error, LocalizedError, Sendable, CaseIterable {
    /// A budget value is out of range.
    case invalidBudget = "invalid_budget"

    public var errorDescription: String? { rawValue }
}

/// The value-free outcome of one admission decision: codes and counts only.
public struct OpenMedGenerativeAdmissionRecord: Sendable, Equatable, Codable, CustomStringConvertible {
    /// What admission decided.
    public enum Decision: String, Sendable, Equatable, Codable, CaseIterable {
        /// The run went ahead with the request's output ceiling.
        case admitted
        /// The run went ahead with the lower `fair` output ceiling.
        case admittedReducedOutput = "admitted_reduced_output"
        /// The run was not started; the result abstained with `resource_limit`.
        case refused
    }

    /// What admission decided.
    public let decision: Decision
    /// The shared admission reason: `ready`, `resources` or `observation_unavailable`.
    public let reason: MultimodalAdmissionReason
    /// The thermal reading (`nominal`, `fair`, `serious`, `critical`), or `nil` when unknown.
    public let thermalState: String?
    /// The request's output token ceiling.
    public let requestedMaxOutputTokens: Int
    /// The ceiling the runtime received, or `nil` when refused.
    public let admittedMaxOutputTokens: Int?
    /// The memory need that was checked, if any.
    public let requiredMemoryBytes: Int64?
    /// The available memory that was read, if known.
    public let availableMemoryBytes: Int64?

    public var description: String {
        var fields = [
            "decision: \(decision.rawValue)",
            "reason: \(reason.rawValue)",
            "thermal: \(thermalState ?? "unknown")",
            "requested_max_output_tokens: \(requestedMaxOutputTokens)",
        ]
        if let admittedMaxOutputTokens { fields.append("admitted_max_output_tokens: \(admittedMaxOutputTokens)") }
        if let requiredMemoryBytes { fields.append("required_memory_bytes: \(requiredMemoryBytes)") }
        if let availableMemoryBytes { fields.append("available_memory_bytes: \(availableMemoryBytes)") }
        return "OpenMedGenerativeAdmissionRecord(\(fields.joined(separator: ", ")))"
    }

    private enum CodingKeys: String, CodingKey {
        case decision, reason
        case thermalState = "thermal_state"
        case requestedMaxOutputTokens = "requested_max_output_tokens"
        case admittedMaxOutputTokens = "admitted_max_output_tokens"
        case requiredMemoryBytes = "required_memory_bytes"
        case availableMemoryBytes = "available_memory_bytes"
    }

    init(
        decision: Decision,
        reason: MultimodalAdmissionReason,
        thermalState: MultimodalThermalState?,
        requestedMaxOutputTokens: Int,
        admittedMaxOutputTokens: Int?,
        requiredMemoryBytes: Int64?,
        availableMemoryBytes: Int64?
    ) {
        self.decision = decision
        self.reason = reason
        self.thermalState = thermalState.map(Self.code)
        self.requestedMaxOutputTokens = requestedMaxOutputTokens
        self.admittedMaxOutputTokens = admittedMaxOutputTokens
        self.requiredMemoryBytes = requiredMemoryBytes
        self.availableMemoryBytes = availableMemoryBytes
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        decision = try container.decode(Decision.self, forKey: .decision)
        guard let reason = MultimodalAdmissionReason(rawValue: try container.decode(String.self, forKey: .reason)) else {
            throw DecodingError.dataCorruptedError(forKey: .reason, in: container, debugDescription: "reason_unsupported")
        }
        self.reason = reason
        thermalState = try container.decodeIfPresent(String.self, forKey: .thermalState)
        if let thermalState, !["nominal", "fair", "serious", "critical"].contains(thermalState) {
            throw DecodingError.dataCorruptedError(forKey: .thermalState, in: container, debugDescription: "thermal_state_unsupported")
        }
        requestedMaxOutputTokens = try container.decode(Int.self, forKey: .requestedMaxOutputTokens)
        admittedMaxOutputTokens = try container.decodeIfPresent(Int.self, forKey: .admittedMaxOutputTokens)
        requiredMemoryBytes = try container.decodeIfPresent(Int64.self, forKey: .requiredMemoryBytes)
        availableMemoryBytes = try container.decodeIfPresent(Int64.self, forKey: .availableMemoryBytes)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(decision, forKey: .decision)
        try container.encode(reason.rawValue, forKey: .reason)
        try container.encodeIfPresent(thermalState, forKey: .thermalState)
        try container.encode(requestedMaxOutputTokens, forKey: .requestedMaxOutputTokens)
        try container.encodeIfPresent(admittedMaxOutputTokens, forKey: .admittedMaxOutputTokens)
        try container.encodeIfPresent(requiredMemoryBytes, forKey: .requiredMemoryBytes)
        try container.encodeIfPresent(availableMemoryBytes, forKey: .availableMemoryBytes)
    }

    private static func code(_ state: MultimodalThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        }
    }
}

/// Admits each generative run through thermal and memory gates before the
/// wrapped runtime is called.
///
/// - `serious` or `critical` thermal state, or an unknown reading: the run is
///   refused and abstains with `resource_limit`; the wrapped runtime is not
///   called.
/// - `fair`: the output token ceiling is lowered to the budget's
///   `fairMaxOutputTokens` when configured.
/// - The memory need (by default the runtime's `estimatedMemoryBytes`) plus
///   headroom must fit in the available memory; otherwise the run abstains with
///   `resource_limit`. When either value is unknown the run is admitted.
///
/// Every result carries an ``OpenMedGenerativeAdmissionRecord`` with codes and
/// counts only. Admission never shortens input, retries, or picks another model.
public final class OpenMedAdmittedGenerativeRuntime: OpenMedGenerativeRuntime {
    /// The capability whose notice a refused result carries.
    public static let noticeCapability = "generate_text"

    private let runtime: any OpenMedGenerativeRuntime
    private let budget: OpenMedGenerativeAdmissionBudget
    private let thermalSource: any MultimodalThermalSource
    private let memorySource: any OpenMedAvailableMemorySource

    /// Wraps a runtime.
    ///
    /// - Parameters:
    ///   - runtime: The runtime to admit runs for.
    ///   - budget: Fair-state ceiling and memory settings.
    ///   - thermalSource: The thermal reading; the system source by default.
    ///   - memorySource: The available-memory reading; the system source by default.
    public init(
        wrapping runtime: any OpenMedGenerativeRuntime,
        budget: OpenMedGenerativeAdmissionBudget = .standard,
        thermalSource: any MultimodalThermalSource = AppleSystemThermalSource(),
        memorySource: any OpenMedAvailableMemorySource = OpenMedSystemAvailableMemorySource()
    ) {
        self.runtime = runtime
        self.budget = budget
        self.thermalSource = thermalSource
        self.memorySource = memorySource
    }

    public var metadata: OpenMedGenerativeRuntimeMetadata { runtime.metadata }

    /// Decides admission for a request from the current readings.
    public func admission(for request: OpenMedGenerationRequest) -> OpenMedGenerativeAdmissionRecord {
        let thermal = thermalSource.current()
        let requested = request.maxOutputTokens
        let required: Int64? = {
            switch budget.memoryRequirement {
            case .runtimeEstimate: runtime.metadata.estimatedMemoryBytes
            case .bytes(let bytes): bytes
            case .notChecked: nil
            }
        }()
        let available = required == nil ? nil : memorySource.availableMemoryBytes()
        func refused(_ reason: MultimodalAdmissionReason) -> OpenMedGenerativeAdmissionRecord {
            OpenMedGenerativeAdmissionRecord(
                decision: .refused, reason: reason, thermalState: thermal,
                requestedMaxOutputTokens: requested, admittedMaxOutputTokens: nil,
                requiredMemoryBytes: required, availableMemoryBytes: available
            )
        }
        switch thermal {
        case nil: return refused(.observationUnavailable)
        case .serious?, .critical?: return refused(.resources)
        case .nominal?, .fair?: break
        }
        if let required, let available {
            let (need, overflow) = required.addingReportingOverflow(budget.memoryHeadroomBytes)
            if overflow || need > available { return refused(.resources) }
        }
        var admitted = requested
        if thermal == .fair, let ceiling = budget.fairMaxOutputTokens { admitted = min(requested, ceiling) }
        return OpenMedGenerativeAdmissionRecord(
            decision: admitted < requested ? .admittedReducedOutput : .admitted,
            reason: .ready, thermalState: thermal,
            requestedMaxOutputTokens: requested, admittedMaxOutputTokens: admitted,
            requiredMemoryBytes: required, availableMemoryBytes: available
        )
    }

    public func stream(_ request: OpenMedGenerationRequest) -> AsyncThrowingStream<OpenMedGenerationEvent, Error> {
        let record = admission(for: request)
        let runtime = runtime
        let metadata = runtime.metadata
        guard let ceiling = record.admittedMaxOutputTokens else {
            let notice = try? OpenMedDisclaimer.forCapability(Self.noticeCapability)
            return OpenMedGenerationStreamDriver.stream(request: request, metadata: metadata) { _ in
                OpenMedGenerationResult.abstained(.resourceLimit, metadata: metadata, notice: notice).withAdmission(record)
            }
        }
        let admitted = ceiling == request.maxOutputTokens ? request : request.withMaxOutputTokens(ceiling)
        return OpenMedGenerationStreamDriver.stream(request: admitted, metadata: metadata) { sink in
            var final: OpenMedGenerationResult?
            for try await event in runtime.stream(admitted) {
                switch event {
                case .delta(let text): sink.emit(text)
                case .final(let result): final = result
                }
            }
            guard let final else {
                if Task.isCancelled { throw CancellationError() }
                throw OpenMedGenerativeRuntimeError.missingFinalEvent
            }
            return final.withAdmission(record)
        }
    }

    public func release() async {
        await runtime.release()
    }
}
