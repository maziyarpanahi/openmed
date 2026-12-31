import Foundation
import XCTest

@testable import OpenMedKit

/// Counts every readiness check and load so tests can prove what was touched.
final class ProvisionedRuntimeProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var readinessChecks = 0
    private var loads = 0

    var readinessCheckCount: Int { lock.withLock { readinessChecks } }
    var loadCount: Int { lock.withLock { loads } }

    func candidate(
        _ runtimeID: String,
        directory: URL = URL(fileURLWithPath: NSTemporaryDirectory()).appending(path: "openmed-synthetic-model"),
        ready: Bool,
        failure: (any Error)? = nil
    ) throws -> OpenMedProvisionedMLXRuntime {
        try OpenMedProvisionedMLXRuntime(
            runtimeID: runtimeID,
            modelDirectory: directory,
            isReady: { _ in
                self.lock.withLock { self.readinessChecks += 1 }
                return ready
            },
            load: { _ in
                self.lock.withLock { self.loads += 1 }
                if let failure { throw failure }
                return OpenMedFakeGenerativeRuntime(
                    metadata: OpenMedGenerativeRuntimeMetadata(runtimeID: runtimeID, modelID: "\(runtimeID).synthetic"),
                    chunks: ["ok"]
                )
            }
        )
    }
}

final class OpenMedGenerativeRuntimeResolverTests: XCTestCase {
    private typealias Skip = OpenMedGenerativeRuntimeSelectionRecord.Skip
    private static let fm = OpenMedGenerativeRuntimeResolver.foundationModelsRuntimeID

    private func resolver(
        _ status: OpenMedFoundationModelsModelStatus,
        language: String? = nil,
        mlx: [OpenMedProvisionedMLXRuntime],
        foundationModelsRuntime: (any OpenMedGenerativeRuntime)? = nil,
        mlxSupported: Bool = true
    ) -> OpenMedGenerativeRuntimeResolver {
        let fmRuntime =
            foundationModelsRuntime
            ?? OpenMedFakeGenerativeRuntime(
                metadata: OpenMedGenerativeRuntimeMetadata(runtimeID: Self.fm, modelID: "synthetic"),
                chunks: ["ok"]
            )
        return OpenMedGenerativeRuntimeResolver(
            language: language,
            mlxRuntimes: mlx,
            probe: FakeFoundationModelsProbe(status),
            makeFoundationModelsRuntime: { fmRuntime },
            mlxSupported: { mlxSupported }
        )
    }

    func testDeviceNotEligiblePicksAReadyMLXRuntimeAndRecordsTheSkip() async throws {
        let probe = ProvisionedRuntimeProbe()
        let resolution = await resolver(
            .unavailable(.deviceNotEligible),
            mlx: [try probe.candidate("openmed.maple", ready: true)]
        )
        .resolve()

        XCTAssertEqual(resolution.record.selectedRuntimeID, "openmed.maple")
        XCTAssertEqual(resolution.record.skipped, [Skip(runtimeID: Self.fm, reason: .deviceNotEligible)])
        XCTAssertEqual(try resolution.requireRuntime().metadata.runtimeID, "openmed.maple")
        XCTAssertEqual(probe.loadCount, 1)
    }

    func testNothingAvailableIsRuntimeUnavailableWithoutLoadingAnything() async throws {
        let probe = ProvisionedRuntimeProbe()
        let resolution = await resolver(
            .unavailable(.modelNotReady),
            mlx: [
                try probe.candidate("openmed.maple", ready: false),
                try probe.candidate("openmed.lfm2", directory: try XCTUnwrap(URL(string: "https://example.invalid/model")), ready: true),
            ]
        )
        .resolve()

        XCTAssertTrue(resolution.record.isRuntimeUnavailable)
        XCTAssertNil(resolution.runtime)
        XCTAssertEqual(
            resolution.record.skipped,
            [
                Skip(runtimeID: Self.fm, reason: .modelNotReady),
                Skip(runtimeID: "openmed.maple", reason: .modelDirectoryNotReady),
                Skip(runtimeID: "openmed.lfm2", reason: .modelDirectoryNotReady),
            ]
        )
        XCTAssertEqual(probe.readinessCheckCount, 1, "a non-file directory is never checked or fetched")
        XCTAssertEqual(probe.loadCount, 0)
        XCTAssertThrowsError(try resolution.requireRuntime()) { error in
            XCTAssertEqual(error as? OpenMedGenerativeRuntimeResolverError, .runtimeUnavailable)
        }
    }

    func testPlatformWithoutMLXNeverChecksOrLoadsMLXRuntimes() async throws {
        let probe = ProvisionedRuntimeProbe()
        let resolution = await resolver(
            .unavailable(.appleIntelligenceNotEnabled),
            mlx: [try probe.candidate("openmed.maple", ready: true)],
            mlxSupported: false
        )
        .resolve()

        XCTAssertTrue(resolution.record.isRuntimeUnavailable)
        XCTAssertEqual(resolution.record.skipped.last, Skip(runtimeID: "openmed.maple", reason: .mlxUnsupportedPlatform))
        XCTAssertEqual(probe.readinessCheckCount, 0)
        XCTAssertEqual(probe.loadCount, 0)
    }

    #if canImport(MLX) && !os(watchOS) && !os(visionOS)
        func testSimulatorBuildNeverSelectsMLX() async throws {
            let probe = ProvisionedRuntimeProbe()
            let resolver = OpenMedGenerativeRuntimeResolver(
                language: nil,
                mlxRuntimes: [try probe.candidate("openmed.maple", ready: true)],
                probe: FakeFoundationModelsProbe(.unavailable(.deviceNotEligible)),
                makeFoundationModelsRuntime: { nil }
            )
            let resolution = await OpenMedMLXRuntimeSupport.$simulatesSimulator.withValue(true) {
                await resolver.resolve()
            }

            XCTAssertTrue(resolution.record.isRuntimeUnavailable)
            XCTAssertEqual(resolution.record.skipped.last?.reason, .mlxUnsupportedPlatform)
            XCTAssertEqual(probe.readinessCheckCount, 0)
            XCTAssertEqual(probe.loadCount, 0)
        }
    #endif

    func testAvailableFoundationModelsIsPreferredAndLaterRuntimesAreNotTouched() async throws {
        let probe = ProvisionedRuntimeProbe()
        let resolution = await resolver(.available, language: "en", mlx: [try probe.candidate("openmed.maple", ready: true)])
            .resolve()

        XCTAssertEqual(resolution.record.selectedRuntimeID, Self.fm)
        XCTAssertEqual(resolution.record.skipped, [Skip(runtimeID: "openmed.maple", reason: .lowerPriority)])
        XCTAssertEqual(probe.readinessCheckCount, 0)
        XCTAssertEqual(probe.loadCount, 0)
    }

    func testUnsupportedLanguageAndMissingAdapterFallThroughToMLX() async throws {
        let probe = ProvisionedRuntimeProbe()
        let language = await resolver(.available, language: "xx", mlx: [try probe.candidate("openmed.maple", ready: true)])
            .resolve()
        let missingAdapter = await OpenMedGenerativeRuntimeResolver(
            language: nil,
            mlxRuntimes: [try probe.candidate("openmed.maple", ready: true)],
            probe: FakeFoundationModelsProbe(.available),
            makeFoundationModelsRuntime: { nil },
            mlxSupported: { true }
        )
        .resolve()

        XCTAssertEqual(language.record.skipped, [Skip(runtimeID: Self.fm, reason: .unsupportedLanguage)])
        XCTAssertEqual(language.record.selectedRuntimeID, "openmed.maple")
        XCTAssertEqual(missingAdapter.record.skipped, [Skip(runtimeID: Self.fm, reason: .frameworkUnavailable)])
        XCTAssertEqual(missingAdapter.record.selectedRuntimeID, "openmed.maple")
    }

    func testLoadFailureIsRecordedWithoutItsErrorAndTheNextRuntimeIsTried() async throws {
        let sentinel = "OMKSENTINEL7Q4Z"
        let probe = ProvisionedRuntimeProbe()
        let resolution = await resolver(
            .frameworkMissing,
            mlx: [
                try probe.candidate("openmed.maple", ready: true, failure: SentinelFrameworkFailure(detail: sentinel)),
                try probe.candidate("openmed.lfm2", ready: true),
            ]
        )
        .resolve()

        XCTAssertEqual(resolution.record.selectedRuntimeID, "openmed.lfm2")
        XCTAssertEqual(
            resolution.record.skipped,
            [
                Skip(runtimeID: Self.fm, reason: .frameworkUnavailable),
                Skip(runtimeID: "openmed.maple", reason: .loadFailed),
            ]
        )
        let encoded = try String(decoding: JSONEncoder().encode(resolution.record), as: UTF8.self)
        for rendering in [resolution.record.description, String(reflecting: resolution.record), encoded] {
            XCTAssertFalse(rendering.contains(sentinel))
        }
    }

    func testRecordRoundTripsAndDescribesOnlyCodes() throws {
        let record = OpenMedGenerativeRuntimeSelectionRecord(
            selectedRuntimeID: nil,
            skipped: [Skip(runtimeID: Self.fm, reason: .deviceNotEligible)]
        )
        let decoded = try JSONDecoder().decode(
            OpenMedGenerativeRuntimeSelectionRecord.self,
            from: JSONEncoder().encode(record)
        )

        XCTAssertEqual(decoded, record)
        XCTAssertEqual(
            record.description,
            "OpenMedGenerativeRuntimeSelectionRecord(selected: runtime_unavailable, skipped: [apple.foundation_models:device_not_eligible])"
        )
    }

    func testRuntimeIdentifiersMustBeControlled() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
        for invalid in ["", "Maple", "-maple", "maple model", "maple/1", String(repeating: "a", count: 65)] {
            XCTAssertThrowsError(
                try OpenMedProvisionedMLXRuntime(
                    runtimeID: invalid,
                    modelDirectory: directory,
                    isReady: { _ in true },
                    load: { _ in OpenMedFakeGenerativeRuntime(chunks: []) }
                ),
                invalid
            ) { error in
                XCTAssertEqual(error as? OpenMedGenerativeRuntimeResolverError, .invalidRuntimeIdentifier)
            }
        }
        XCTAssertNoThrow(try ProvisionedRuntimeProbe().candidate("openmed.lfm2-1_2b", ready: false))
    }

    func testResolverSourceHasNoNetworkReferences() throws {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<3 { root.deleteLastPathComponent() }
        let text = try String(
            contentsOf: root.appending(path: "Sources/OpenMedKit/OpenMedGenerativeRuntimeResolver.swift"),
            encoding: .utf8
        )
        for forbidden in ["URLSession", "URLRequest", "import Network", "NWConnection", "download(", "://"] {
            XCTAssertFalse(text.contains(forbidden), "the resolver references \(forbidden)")
        }
    }

    #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
        func testFoundationModelsIdentifierMatchesTheAdapter() throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else {
                throw XCTSkip("FoundationModels needs iOS 26, macOS 26 or visionOS 26")
            }
            XCTAssertEqual(Self.fm, OpenMedFoundationModelsRuntime.runtimeID)
        }
    #endif

    #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(MLXNN) && canImport(Tokenizers) && !os(watchOS) && !os(visionOS)
        func testMapleCandidateWithAnIncompleteDirectoryIsNotLoaded() async throws {
            let directory = FileManager.default.temporaryDirectory.appending(path: "openmed-resolver-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let resolution = await resolver(
                .unavailable(.deviceNotEligible),
                mlx: [.maple(modelDirectory: directory)]
            )
            .resolve()

            XCTAssertEqual(OpenMedProvisionedMLXRuntime.maple(modelDirectory: directory).runtimeID, OpenMedMaple.runtimeID)
            XCTAssertTrue(resolution.record.isRuntimeUnavailable)
            XCTAssertEqual(resolution.record.skipped.last, Skip(runtimeID: OpenMedMaple.runtimeID, reason: .modelDirectoryNotReady))
        }
    #endif
}
