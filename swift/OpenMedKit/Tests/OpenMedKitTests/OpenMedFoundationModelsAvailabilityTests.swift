import Foundation
import XCTest

@testable import OpenMedKit

#if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
    import FoundationModels
#endif

/// A scripted availability source. It never touches the real framework.
final class FakeFoundationModelsProbe: OpenMedFoundationModelsProbe, @unchecked Sendable {
    private let lock = NSLock()
    private let status: OpenMedFoundationModelsModelStatus
    private let languages: Set<String>
    private var languageQueries: [String] = []

    init(_ status: OpenMedFoundationModelsModelStatus, languages: Set<String> = ["en", "fr"]) {
        self.status = status
        self.languages = languages
    }

    var queriedLanguages: [String] { lock.withLock { languageQueries } }

    func modelStatus() -> OpenMedFoundationModelsModelStatus { status }

    func supportsLanguage(_ language: String) -> Bool {
        lock.withLock { languageQueries.append(language) }
        let base = language.split(separator: "-").first.map(String.init) ?? language
        return languages.contains(language) || languages.contains(base)
    }
}

final class OpenMedFoundationModelsAvailabilityTests: XCTestCase {
    func testEachFrameworkStatusMapsToExactlyOneCase() {
        let table: [(OpenMedFoundationModelsModelStatus, OpenMedFoundationModelsAvailability)] = [
            (.available, .available),
            (.unavailable(.deviceNotEligible), .deviceNotEligible),
            (.unavailable(.appleIntelligenceNotEnabled), .appleIntelligenceNotEnabled),
            (.unavailable(.modelNotReady), .modelNotReady),
            (.unavailable(.unrecognized), .frameworkUnavailable),
            (.frameworkMissing, .frameworkUnavailable),
        ]
        for (status, expected) in table {
            XCTAssertEqual(
                OpenMedFoundationModelsAvailability.current(probe: FakeFoundationModelsProbe(status)),
                expected,
                "\(status)"
            )
        }
        let reached = Set(table.map(\.1))
        XCTAssertEqual(reached, Set(OpenMedFoundationModelsAvailability.allCases).subtracting([.unsupportedLanguage]))
    }

    func testUnsupportedLanguageWinsOnlyWhenTheModelIsOtherwiseAvailable() {
        let ready = FakeFoundationModelsProbe(.available, languages: ["en"])
        XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: "en-GB", probe: ready), .available)
        XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: "xx", probe: ready), .unsupportedLanguage)
        XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: "  ", probe: ready), .unsupportedLanguage)
        XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: nil, probe: ready), .available)
        XCTAssertEqual(ready.queriedLanguages, ["en-GB", "xx"])

        let notReady = FakeFoundationModelsProbe(.unavailable(.modelNotReady), languages: [])
        XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: "xx", probe: notReady), .modelNotReady)
        XCTAssertTrue(notReady.queriedLanguages.isEmpty, "language is checked only when the model is ready")
    }

    func testMissingFrameworkReturnsFrameworkUnavailableWithoutReadingTheModel() {
        OpenMedSystemFoundationModelsProbe.$simulatesMissingFramework.withValue(true) {
            let probe = OpenMedSystemFoundationModelsProbe()
            XCTAssertEqual(probe.modelStatus(), .frameworkMissing)
            XCTAssertFalse(probe.supportsLanguage("en"))
            XCTAssertEqual(OpenMedFoundationModelsAvailability.current(language: "en", probe: probe), .frameworkUnavailable)
        }
    }

    func testAbstentionCodesForUnavailableStates() {
        XCTAssertNil(OpenMedFoundationModelsAvailability.available.abstention)
        XCTAssertEqual(OpenMedFoundationModelsAvailability.unsupportedLanguage.abstention, .languageUnsupported)
        for state in [
            OpenMedFoundationModelsAvailability.deviceNotEligible, .appleIntelligenceNotEnabled, .modelNotReady,
            .frameworkUnavailable,
        ] {
            XCTAssertEqual(state.abstention, .providerUnavailable)
            XCTAssertFalse(state.isAvailable)
        }
        XCTAssertTrue(OpenMedFoundationModelsAvailability.available.isAvailable)
    }

    func testRawValuesAreSnakeCaseCodes() {
        XCTAssertEqual(
            OpenMedFoundationModelsAvailability.allCases.map(\.rawValue),
            [
                "available", "device_not_eligible", "apple_intelligence_not_enabled", "model_not_ready",
                "unsupported_language", "framework_unavailable",
            ]
        )
    }

    func testFrameworkReasonsMapOneToOne() throws {
        #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else {
                throw XCTSkip("FoundationModels needs iOS 26, macOS 26 or visionOS 26")
            }
            // Plain enum values only: no session is created and Apple Intelligence is not queried.
            let table: [(SystemLanguageModel.Availability, OpenMedFoundationModelsModelStatus)] = [
                (.available, .available),
                (.unavailable(.deviceNotEligible), .unavailable(.deviceNotEligible)),
                (.unavailable(.appleIntelligenceNotEnabled), .unavailable(.appleIntelligenceNotEnabled)),
                (.unavailable(.modelNotReady), .unavailable(.modelNotReady)),
            ]
            for (framework, expected) in table {
                XCTAssertEqual(OpenMedSystemFoundationModelsProbe.status(from: framework), expected)
            }
        #else
            throw XCTSkip("FoundationModels is not available in this toolchain")
        #endif
    }
}
