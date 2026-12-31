import Foundation
import XCTest

@testable import OpenMedKit

final class OpenMedFoundationModelsGuardTests: XCTestCase {
    private static let remoteModel = OpenMedFoundationModelsModelDescriptor(
        identifier: "example.server_model",
        isOnDevice: false
    )

    private func refusal(_ configuration: OpenMedFoundationModelsSessionConfiguration) -> OpenMedFoundationModelsRuntimeError? {
        do {
            try OpenMedFoundationModelsGuard.validate(configuration)
            return nil
        } catch {
            return error as? OpenMedFoundationModelsRuntimeError
        }
    }

    func testOnlyTheAllowlistedOnDeviceModelIsAccepted() {
        XCTAssertNil(refusal(OpenMedFoundationModelsSessionConfiguration()))
        XCTAssertEqual(refusal(.init(model: Self.remoteModel)), .offDevicePathRefused)
        // An on-device flag alone is not enough: the identifier must be allowlisted.
        XCTAssertEqual(
            refusal(.init(model: .init(identifier: "apple.system_language_model.adapter", isOnDevice: true))),
            .offDevicePathRefused
        )
        XCTAssertEqual(
            refusal(.init(model: .init(identifier: OpenMedFoundationModelsModelDescriptor.systemDefault.identifier, isOnDevice: false))),
            .offDevicePathRefused
        )
    }

    func testToolsAreRefusedWithAFixedCode() {
        let configuration = OpenMedFoundationModelsSessionConfiguration(tools: [.init(name: "fetch_record")])
        XCTAssertEqual(refusal(configuration), .toolsRefused)
        XCTAssertEqual(OpenMedFoundationModelsRuntimeError.toolsRefused.rawValue, "tools_refused")
    }

    func testOptionsNamingRemotePathsAreRefused() {
        for (key, value) in [
            ("model_source", "private cloud compute"),
            ("fallback", "server"),
            ("endpoint", "local"),
            ("route", "PCC"),
            ("transport", "https"),
        ] {
            XCTAssertEqual(refusal(.init(options: [key: value])), .offDevicePathRefused, key)
        }
        XCTAssertEqual(refusal(.init(options: ["temperature_floor": "0"])), .optionUnsupported)
    }

    func testRefusalCodesAreValueFree() {
        XCTAssertEqual(
            OpenMedFoundationModelsRuntimeError.allCases.map(\.rawValue),
            ["off_device_path_refused", "tools_refused", "option_unsupported"]
        )
        for error in OpenMedFoundationModelsRuntimeError.allCases {
            XCTAssertEqual(error.localizedDescription, error.rawValue)
        }
    }

    func testAdapterSourcesHaveNoNetworkReferences() throws {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<3 { root.deleteLastPathComponent() }
        let sources = root.appending(path: "Sources/OpenMedKit")
        for file in ["OpenMedFoundationModelsRuntime.swift", "OpenMedFoundationModelsAvailability.swift"] {
            let text = try String(contentsOf: sources.appending(path: file), encoding: .utf8)
            for forbidden in ["URLSession", "URLRequest", "import Network", "NWConnection", "NWPath"] {
                XCTAssertFalse(text.contains(forbidden), "\(file) references \(forbidden)")
            }
        }
    }

    #if canImport(FoundationModels) && !os(watchOS) && !os(tvOS)
        private static var skip: XCTSkip { XCTSkip("FoundationModels needs iOS 26, macOS 26 or visionOS 26") }

        func testNonLocalModelIsRefusedBeforeASessionIsCreated() throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["never"])
            XCTAssertThrowsError(
                try OpenMedFoundationModelsRuntime(
                    configuration: .init(model: Self.remoteModel),
                    sessionFactory: factory,
                    probe: FakeFoundationModelsProbe(.available),
                    contextTokenLimit: 4_096
                )
            ) { error in
                XCTAssertEqual(error as? OpenMedFoundationModelsRuntimeError, .offDevicePathRefused)
            }
            XCTAssertTrue(factory.createdSessions.isEmpty)
        }

        func testSessionWithAToolIsRefusedBeforeCreation() throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(snapshots: ["never"])
            XCTAssertThrowsError(
                try OpenMedFoundationModelsRuntime(
                    configuration: .init(tools: [.init(name: "web_search")]),
                    sessionFactory: factory,
                    probe: FakeFoundationModelsProbe(.available),
                    contextTokenLimit: 4_096
                )
            ) { error in
                XCTAssertEqual(error as? OpenMedFoundationModelsRuntimeError, .toolsRefused)
            }
            XCTAssertTrue(factory.createdSessions.isEmpty)
        }

        func testSystemFactoryBuildsOnlyTheAllowlistedModel() throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            // Refusals happen before any SystemLanguageModel is touched.
            XCTAssertThrowsError(try OpenMedSystemFoundationModelsSessionFactory.systemModel(for: Self.remoteModel)) {
                XCTAssertEqual($0 as? OpenMedFoundationModelsRuntimeError, .offDevicePathRefused)
            }
            XCTAssertThrowsError(
                try OpenMedSystemFoundationModelsSessionFactory().makeSession(
                    model: .systemDefault,
                    instructions: OpenMedFoundationModelsRuntime.instructions,
                    tools: [.init(name: "web_search")]
                )
            ) {
                XCTAssertEqual($0 as? OpenMedFoundationModelsRuntimeError, .toolsRefused)
            }
        }

        func testFrameworkErrorAbstainsWithNoSecondAttempt() async throws {
            guard #available(iOS 26.0, macOS 26.0, visionOS 26.0, *) else { throw Self.skip }
            let factory = FakeFoundationModelsSessionFactory(
                snapshots: [],
                failure: SentinelFrameworkFailure(detail: "framework detail")
            )
            let runtime = try OpenMedFoundationModelsRuntime(
                sessionFactory: factory,
                probe: FakeFoundationModelsProbe(.available),
                contextTokenLimit: 4_096
            )
            let result = try await runtime.generate(OpenMedGenerationRequest(prompt: "Synthetic."))

            XCTAssertEqual(result.finishReason, .abstained)
            XCTAssertNotNil(result.abstention)
            XCTAssertNil(result.text)
            XCTAssertEqual(factory.createdSessions.count, 1, "a failed request must not open a second session")
            XCTAssertEqual(factory.receivedPrompts.count, 1, "a failed request must not be generated twice")
        }
    #endif
}
