import Foundation

#if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
    import FoundationModels
#endif

/// Whether Apple Foundation Models can serve a request on this device, and
/// if not, why.
///
/// The cases are closed and value-free, so an app can decide before a user
/// starts whether to offer Foundation Models, prepare a provisioned MLX
/// fallback, or abstain. Reading availability never starts a session, never
/// downloads anything and never sends anything off the device.
public enum OpenMedFoundationModelsAvailability: String, Sendable, CaseIterable, Codable {
    /// The on-device system model is ready and supports the request language.
    case available
    /// This device cannot run Apple Intelligence.
    case deviceNotEligible = "device_not_eligible"
    /// Apple Intelligence is turned off in Settings.
    case appleIntelligenceNotEnabled = "apple_intelligence_not_enabled"
    /// The system model is still downloading or otherwise not ready.
    case modelNotReady = "model_not_ready"
    /// The model is ready but does not support the request language.
    case unsupportedLanguage = "unsupported_language"
    /// The `FoundationModels` framework or the required OS version is missing,
    /// or the framework reported a reason this OpenMedKit release does not know.
    case frameworkUnavailable = "framework_unavailable"

    /// Whether Foundation Models can serve the request.
    public var isAvailable: Bool { self == .available }

    /// The generative abstention code for an unavailable state, or `nil` when
    /// available: `language_unsupported` for an unsupported language and
    /// `provider_unavailable` otherwise.
    public var abstention: MultimodalAbstentionReason? {
        switch self {
        case .available: return nil
        case .unsupportedLanguage: return .languageUnsupported
        case .deviceNotEligible, .appleIntelligenceNotEnabled, .modelNotReady, .frameworkUnavailable:
            return .providerUnavailable
        }
    }

    /// Reads the current availability for a request language.
    ///
    /// Framework state is checked first, then the language: an unsupported
    /// language returns ``unsupportedLanguage`` even when the model is
    /// otherwise available. A `nil` language skips the language check; an
    /// empty or malformed code is unsupported.
    ///
    /// - Parameters:
    ///   - language: BCP 47 language of the source text, such as `en` or
    ///     `fr-CA`, or `nil` when unknown.
    ///   - probe: The availability source. The default reads the system model.
    /// - Returns: The closed availability case.
    public static func current(
        language: String? = nil,
        probe: any OpenMedFoundationModelsProbe = OpenMedSystemFoundationModelsProbe()
    ) -> OpenMedFoundationModelsAvailability {
        switch probe.modelStatus() {
        case .frameworkMissing:
            return .frameworkUnavailable
        case .unavailable(let reason):
            switch reason {
            case .deviceNotEligible: return .deviceNotEligible
            case .appleIntelligenceNotEnabled: return .appleIntelligenceNotEnabled
            case .modelNotReady: return .modelNotReady
            case .unrecognized: return .frameworkUnavailable
            }
        case .available:
            guard let language else { return .available }
            let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, probe.supportsLanguage(trimmed) else { return .unsupportedLanguage }
            return .available
        }
    }
}

/// The system model's state as the framework reports it, without framework types.
public enum OpenMedFoundationModelsModelStatus: Sendable, Equatable {
    /// Why the framework reports the system model unavailable.
    public enum UnavailableReason: String, Sendable, Equatable, CaseIterable {
        case deviceNotEligible = "device_not_eligible"
        case appleIntelligenceNotEnabled = "apple_intelligence_not_enabled"
        case modelNotReady = "model_not_ready"
        /// A reason added by a later framework release.
        case unrecognized
    }

    /// The system model is ready.
    case available
    /// The framework reports the model unavailable.
    case unavailable(UnavailableReason)
    /// The framework or required OS version is missing.
    case frameworkMissing
}

/// An injectable source of Foundation Models availability.
///
/// Implementations must be side-effect free: they never start a session,
/// download assets or use the network.
public protocol OpenMedFoundationModelsProbe: Sendable {
    /// The system model's current state.
    func modelStatus() -> OpenMedFoundationModelsModelStatus

    /// Whether the system model supports a BCP 47 language such as `en` or `fr-CA`.
    func supportsLanguage(_ language: String) -> Bool
}

/// Reads availability from the on-device `SystemLanguageModel`.
///
/// On toolchains without the `FoundationModels` module, on watchOS and tvOS,
/// and below iOS 26, macOS 26 and visionOS 26, it reports
/// ``OpenMedFoundationModelsModelStatus/frameworkMissing``.
public struct OpenMedSystemFoundationModelsProbe: OpenMedFoundationModelsProbe {
    /// Test seam: makes the current task behave as if the framework were
    /// missing. It can only withdraw availability, never grant it.
    @TaskLocal static var simulatesMissingFramework = false

    /// Creates the system probe.
    public init() {}

    public func modelStatus() -> OpenMedFoundationModelsModelStatus {
        guard !Self.simulatesMissingFramework else { return .frameworkMissing }
        #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
            if #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) {
                return Self.status(from: SystemLanguageModel.default.availability)
            }
        #endif
        return .frameworkMissing
    }

    public func supportsLanguage(_ language: String) -> Bool {
        guard !Self.simulatesMissingFramework else { return false }
        #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
            if #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) {
                return SystemLanguageModel.default.supportsLocale(Locale(identifier: language))
            }
        #endif
        return false
    }

    #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
        /// Maps the framework's availability to OpenMedKit's status, one case each.
        @available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
        static func status(from availability: SystemLanguageModel.Availability) -> OpenMedFoundationModelsModelStatus {
            switch availability {
            case .available:
                return .available
            case .unavailable(let reason):
                switch reason {
                case .deviceNotEligible: return .unavailable(.deviceNotEligible)
                case .appleIntelligenceNotEnabled: return .unavailable(.appleIntelligenceNotEnabled)
                case .modelNotReady: return .unavailable(.modelNotReady)
                @unknown default: return .unavailable(.unrecognized)
                }
            }
        }
    #endif
}
