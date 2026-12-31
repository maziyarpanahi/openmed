import Foundation

/// Refusals from ``OpenMedGenerativeRuntimeResolver``. The raw value is the
/// code; no case carries a value.
public enum OpenMedGenerativeRuntimeResolverError: String, Error, LocalizedError, Sendable, CaseIterable {
    /// No on-device runtime could be selected.
    case runtimeUnavailable = "runtime_unavailable"
    /// A provisioned runtime identifier is not a controlled identifier.
    case invalidRuntimeIdentifier = "invalid_runtime_identifier"

    public var errorDescription: String? { rawValue }
}

/// Why the resolver passed over a runtime. The raw value is the code.
public enum OpenMedGenerativeRuntimeSkipReason: String, Sendable, CaseIterable, Codable {
    /// Foundation Models: the device cannot run Apple Intelligence.
    case deviceNotEligible = "device_not_eligible"
    /// Foundation Models: Apple Intelligence is turned off.
    case appleIntelligenceNotEnabled = "apple_intelligence_not_enabled"
    /// Foundation Models: the system model is still downloading or preparing.
    case modelNotReady = "model_not_ready"
    /// Foundation Models: the request language is not supported.
    case unsupportedLanguage = "unsupported_language"
    /// Foundation Models: the framework or OS version is missing.
    case frameworkUnavailable = "framework_unavailable"
    /// MLX: this process cannot run MLX (the iOS Simulator or an Intel Mac).
    case mlxUnsupportedPlatform = "mlx_unsupported_platform"
    /// MLX: the model directory is not a complete local directory.
    case modelDirectoryNotReady = "model_directory_not_ready"
    /// MLX: loading the local model failed. The error itself is dropped.
    case loadFailed = "load_failed"
    /// A runtime earlier in the order was selected, so this one was not tried.
    case lowerPriority = "lower_priority"

    init?(_ availability: OpenMedFoundationModelsAvailability) {
        switch availability {
        case .available: return nil
        case .deviceNotEligible: self = .deviceNotEligible
        case .appleIntelligenceNotEnabled: self = .appleIntelligenceNotEnabled
        case .modelNotReady: self = .modelNotReady
        case .unsupportedLanguage: self = .unsupportedLanguage
        case .frameworkUnavailable: self = .frameworkUnavailable
        }
    }
}

/// A value-free record of one resolution: the selected runtime identifier and
/// why every other configured runtime was passed over.
public struct OpenMedGenerativeRuntimeSelectionRecord: Sendable, Equatable, Codable, CustomStringConvertible {
    /// One runtime that was not selected.
    public struct Skip: Sendable, Equatable, Codable {
        /// The runtime's controlled identifier.
        public let runtimeID: String
        /// Why it was passed over.
        public let reason: OpenMedGenerativeRuntimeSkipReason

        public init(runtimeID: String, reason: OpenMedGenerativeRuntimeSkipReason) {
            self.runtimeID = runtimeID
            self.reason = reason
        }
    }

    /// The selected runtime identifier, or `nil` when no runtime was available.
    public let selectedRuntimeID: String?
    /// The runtimes that were passed over, in resolution order.
    public let skipped: [Skip]

    public init(selectedRuntimeID: String?, skipped: [Skip]) {
        self.selectedRuntimeID = selectedRuntimeID
        self.skipped = skipped
    }

    /// Whether no on-device runtime was available.
    public var isRuntimeUnavailable: Bool { selectedRuntimeID == nil }

    public var description: String {
        let skips = skipped.map { "\($0.runtimeID):\($0.reason.rawValue)" }.joined(separator: ", ")
        return "OpenMedGenerativeRuntimeSelectionRecord(selected: \(selectedRuntimeID ?? OpenMedGenerativeRuntimeResolverError.runtimeUnavailable.rawValue), skipped: [\(skips)])"
    }
}

/// The outcome of ``OpenMedGenerativeRuntimeResolver/resolve()``.
public struct OpenMedGenerativeRuntimeResolution: Sendable {
    /// The selected runtime, or `nil` when none was available.
    public let runtime: (any OpenMedGenerativeRuntime)?
    /// The value-free record of the choice.
    public let record: OpenMedGenerativeRuntimeSelectionRecord

    /// Returns the selected runtime.
    ///
    /// - Throws: ``OpenMedGenerativeRuntimeResolverError/runtimeUnavailable``
    ///   when no on-device runtime was available.
    public func requireRuntime() throws -> any OpenMedGenerativeRuntime {
        guard let runtime else { throw OpenMedGenerativeRuntimeResolverError.runtimeUnavailable }
        return runtime
    }
}

/// An MLX runtime whose model the app has already placed on the device.
///
/// The resolver only checks the directory and calls `load`; it never fetches
/// a model. A directory URL that is not a file URL is never ready.
public struct OpenMedProvisionedMLXRuntime: Sendable {
    /// Controlled identifier recorded in ``OpenMedGenerativeRuntimeSelectionRecord``.
    public let runtimeID: String
    /// The local model directory.
    public let modelDirectory: URL
    let isReady: @Sendable (URL) -> Bool
    let load: @Sendable (URL) async throws -> any OpenMedGenerativeRuntime

    /// Describes a provisioned MLX runtime.
    ///
    /// - Parameters:
    ///   - runtimeID: Lowercase ASCII letters, digits, `.`, `_` or `-`, starting
    ///     with a letter or digit, at most 64 characters (for example `openmed.lfm2`).
    ///   - modelDirectory: The complete local model directory.
    ///   - isReady: Whether `modelDirectory` holds every file the runtime needs.
    ///     It must only inspect local files.
    ///   - load: Loads the runtime from `modelDirectory` without network access.
    /// - Throws: ``OpenMedGenerativeRuntimeResolverError/invalidRuntimeIdentifier``.
    public init(
        runtimeID: String,
        modelDirectory: URL,
        isReady: @escaping @Sendable (URL) -> Bool,
        load: @escaping @Sendable (URL) async throws -> any OpenMedGenerativeRuntime
    ) throws {
        guard Self.isControlledIdentifier(runtimeID) else {
            throw OpenMedGenerativeRuntimeResolverError.invalidRuntimeIdentifier
        }
        self.init(validated: runtimeID, modelDirectory: modelDirectory, isReady: isReady, load: load)
    }

    init(
        validated runtimeID: String,
        modelDirectory: URL,
        isReady: @escaping @Sendable (URL) -> Bool,
        load: @escaping @Sendable (URL) async throws -> any OpenMedGenerativeRuntime
    ) {
        self.runtimeID = runtimeID
        self.modelDirectory = modelDirectory
        self.isReady = isReady
        self.load = load
    }

    static func isControlledIdentifier(_ value: String) -> Bool {
        let scalars = Array(value.unicodeScalars)
        guard (1...64).contains(scalars.count), let first = scalars.first else { return false }
        func isLowerAlphanumeric(_ scalar: Unicode.Scalar) -> Bool {
            ("a"..."z").contains(scalar) || ("0"..."9").contains(scalar)
        }
        return isLowerAlphanumeric(first)
            && scalars.allSatisfy { isLowerAlphanumeric($0) || $0 == "." || $0 == "_" || $0 == "-" }
    }
}

#if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(MLXNN) && canImport(Tokenizers) && !os(watchOS) && !os(visionOS)
    extension OpenMedProvisionedMLXRuntime {
        /// The pinned Maple model in a complete local directory.
        public static func maple(modelDirectory: URL) -> OpenMedProvisionedMLXRuntime {
            OpenMedProvisionedMLXRuntime(
                validated: OpenMedMaple.runtimeID,
                modelDirectory: modelDirectory,
                isReady: { OpenMedMaple.isModelDirectoryReady($0) },
                load: { try await OpenMedMaple(modelDirectoryURL: $0) }
            )
        }
    }
#endif

/// Chooses an on-device generative runtime: Apple Foundation Models first,
/// then caller-provisioned MLX runtimes in order.
///
/// The resolver never downloads a model and never calls a network service.
/// Foundation Models is selected only when
/// ``OpenMedFoundationModelsAvailability`` reports it available for the
/// language. An MLX runtime is selected only when MLX can run in this process
/// (never on the iOS Simulator), its directory is a complete local directory,
/// and it loads. When nothing qualifies the result is
/// ``OpenMedGenerativeRuntimeResolverError/runtimeUnavailable``.
public struct OpenMedGenerativeRuntimeResolver: Sendable {
    /// The identifier recorded for Apple Foundation Models.
    public static let foundationModelsRuntimeID = "apple.foundation_models"

    private let language: String?
    private let mlxRuntimes: [OpenMedProvisionedMLXRuntime]
    private let probe: any OpenMedFoundationModelsProbe
    private let makeFoundationModelsRuntime: @Sendable () -> (any OpenMedGenerativeRuntime)?
    private let mlxSupported: @Sendable () -> Bool

    /// Creates a resolver.
    ///
    /// - Parameters:
    ///   - language: BCP 47 language of the source text, if known.
    ///   - mlxRuntimes: Provisioned MLX runtimes, most preferred first.
    public init(language: String? = nil, mlxRuntimes: [OpenMedProvisionedMLXRuntime] = []) {
        self.init(
            language: language,
            mlxRuntimes: mlxRuntimes,
            probe: OpenMedSystemFoundationModelsProbe(),
            makeFoundationModelsRuntime: Self.systemFoundationModelsRuntime,
            mlxSupported: Self.systemMLXSupported
        )
    }

    /// Dependency injection for tests.
    init(
        language: String?,
        mlxRuntimes: [OpenMedProvisionedMLXRuntime],
        probe: any OpenMedFoundationModelsProbe,
        makeFoundationModelsRuntime: @escaping @Sendable () -> (any OpenMedGenerativeRuntime)?,
        mlxSupported: @escaping @Sendable () -> Bool = OpenMedGenerativeRuntimeResolver.systemMLXSupported
    ) {
        self.language = language
        self.mlxRuntimes = mlxRuntimes
        self.probe = probe
        self.makeFoundationModelsRuntime = makeFoundationModelsRuntime
        self.mlxSupported = mlxSupported
    }

    /// Resolves the first available on-device runtime.
    public func resolve() async -> OpenMedGenerativeRuntimeResolution {
        var skipped: [OpenMedGenerativeRuntimeSelectionRecord.Skip] = []
        var selected: (id: String, runtime: any OpenMedGenerativeRuntime)?

        let availability = OpenMedFoundationModelsAvailability.current(language: language, probe: probe)
        if let reason = OpenMedGenerativeRuntimeSkipReason(availability) {
            skipped.append(.init(runtimeID: Self.foundationModelsRuntimeID, reason: reason))
        } else if let runtime = makeFoundationModelsRuntime() {
            selected = (Self.foundationModelsRuntimeID, runtime)
        } else {
            skipped.append(.init(runtimeID: Self.foundationModelsRuntimeID, reason: .frameworkUnavailable))
        }

        let canRunMLX = mlxSupported()
        for candidate in mlxRuntimes {
            if selected != nil {
                skipped.append(.init(runtimeID: candidate.runtimeID, reason: .lowerPriority))
                continue
            }
            guard canRunMLX else {
                skipped.append(.init(runtimeID: candidate.runtimeID, reason: .mlxUnsupportedPlatform))
                continue
            }
            // Only a local directory can be ready; nothing is ever fetched.
            guard candidate.modelDirectory.isFileURL, candidate.isReady(candidate.modelDirectory) else {
                skipped.append(.init(runtimeID: candidate.runtimeID, reason: .modelDirectoryNotReady))
                continue
            }
            do {
                selected = (candidate.runtimeID, try await candidate.load(candidate.modelDirectory))
            } catch {
                skipped.append(.init(runtimeID: candidate.runtimeID, reason: .loadFailed))
            }
        }

        return OpenMedGenerativeRuntimeResolution(
            runtime: selected?.runtime,
            record: OpenMedGenerativeRuntimeSelectionRecord(selectedRuntimeID: selected?.id, skipped: skipped)
        )
    }

    /// Whether MLX can run in the current task; never on the iOS Simulator.
    static let systemMLXSupported: @Sendable () -> Bool = {
        #if canImport(MLX) && !os(watchOS) && !os(visionOS)
            OpenMedMLXRuntimeSupport.isSupported
        #else
            false
        #endif
    }

    /// The on-device Foundation Models adapter where the OS provides it.
    static let systemFoundationModelsRuntime: @Sendable () -> (any OpenMedGenerativeRuntime)? = {
        #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
            if #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) {
                return OpenMedFoundationModelsRuntime()
            }
        #endif
        return nil
    }
}
