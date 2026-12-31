import Foundation
import XCTest

@testable import OpenMedKit

private struct NoThermalObservation: ThermalObservationSubscription {
    func cancel() {}
}

/// A fixed thermal reading.
private struct FixedThermalSource: MultimodalThermalSource {
    let state: MultimodalThermalState?
    func current() -> MultimodalThermalState? { state }
    func observe(_ change: @escaping @Sendable () -> Void) -> any ThermalObservationSubscription {
        NoThermalObservation()
    }
}

/// A fixed available-memory reading.
private struct FixedMemorySource: OpenMedAvailableMemorySource {
    let bytes: Int64?
    func availableMemoryBytes() -> Int64? { bytes }
}

final class GenerativeAdmissionTests: XCTestCase {
    private static let sentinel = "OMKSENTINEL7Q4Z"

    private func fake(estimatedMemoryBytes: Int64? = nil, chunks: [String] = ["a", "b", "c", "d"]) -> OpenMedFakeGenerativeRuntime {
        OpenMedFakeGenerativeRuntime(
            metadata: OpenMedGenerativeRuntimeMetadata(
                runtimeID: "openmed.fake",
                modelID: "openmed.fake.scripted",
                estimatedMemoryBytes: estimatedMemoryBytes
            ),
            chunks: chunks
        )
    }

    private func admitted(
        _ runtime: OpenMedFakeGenerativeRuntime,
        thermal: MultimodalThermalState?,
        memory: Int64? = nil,
        budget: OpenMedGenerativeAdmissionBudget = .standard
    ) -> OpenMedAdmittedGenerativeRuntime {
        OpenMedAdmittedGenerativeRuntime(
            wrapping: runtime,
            budget: budget,
            thermalSource: FixedThermalSource(state: thermal),
            memorySource: FixedMemorySource(bytes: memory)
        )
    }

    func testCriticalThermalStateAbstainsBeforeTheRuntimeIsCalled() async throws {
        for state in [MultimodalThermalState.serious, .critical] {
            let runtime = fake()
            let result = try await admitted(runtime, thermal: state).generate(OpenMedGenerationRequest(prompt: "Synthetic."))

            XCTAssertEqual(result.finishReason, .abstained)
            XCTAssertEqual(result.abstention, .resourceLimit)
            XCTAssertNil(result.text)
            XCTAssertEqual(runtime.streamCallCount, 0)
            XCTAssertEqual(result.admission?.decision, .refused)
            XCTAssertEqual(result.admission?.reason, .resources)
            XCTAssertNil(result.admission?.admittedMaxOutputTokens)
            XCTAssertNotNil(result.notice)
        }
    }

    func testUnknownThermalReadingIsRefused() async throws {
        let runtime = fake()
        let result = try await admitted(runtime, thermal: nil).generate(OpenMedGenerationRequest(prompt: "Synthetic."))

        XCTAssertEqual(result.abstention, .resourceLimit)
        XCTAssertEqual(result.admission?.reason, .observationUnavailable)
        XCTAssertNil(result.admission?.thermalState)
        XCTAssertEqual(runtime.streamCallCount, 0)
    }

    func testFairStateLowersTheOutputCeilingToTheBudget() async throws {
        let runtime = fake()
        let budget = try OpenMedGenerativeAdmissionBudget(fairMaxOutputTokens: 2)
        let result = try await admitted(runtime, thermal: .fair, budget: budget)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 64))

        XCTAssertEqual(runtime.lastReceivedRequest?.maxOutputTokens, 2)
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.text, "ab")
        XCTAssertEqual(result.admission?.decision, .admittedReducedOutput)
        XCTAssertEqual(result.admission?.requestedMaxOutputTokens, 64)
        XCTAssertEqual(result.admission?.admittedMaxOutputTokens, 2)
        XCTAssertEqual(result.admission?.thermalState, "fair")
    }

    func testFairStateWithoutACeilingOrALowerRequestKeepsTheRequest() async throws {
        let unconfigured = fake()
        _ = try await admitted(unconfigured, thermal: .fair)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 64))
        let alreadyLower = fake()
        let result = try await admitted(alreadyLower, thermal: .fair, budget: try .init(fairMaxOutputTokens: 128))
            .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 64))
        let nominal = fake()
        _ = try await admitted(nominal, thermal: .nominal, budget: try .init(fairMaxOutputTokens: 2))
            .generate(OpenMedGenerationRequest(prompt: "Synthetic.", maxOutputTokens: 64))

        XCTAssertEqual(unconfigured.lastReceivedRequest?.maxOutputTokens, 64)
        XCTAssertEqual(alreadyLower.lastReceivedRequest?.maxOutputTokens, 64)
        XCTAssertEqual(result.admission?.decision, .admitted)
        XCTAssertEqual(nominal.lastReceivedRequest?.maxOutputTokens, 64)
    }

    func testMemoryEstimateAboveAvailableMemoryAbstains() async throws {
        let tooLarge = fake(estimatedMemoryBytes: 4_000)
        let refused = try await admitted(tooLarge, thermal: .nominal, memory: 3_000)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
        let headroom = fake(estimatedMemoryBytes: 2_500)
        let refusedForHeadroom = try await admitted(
            headroom,
            thermal: .nominal,
            memory: 3_000,
            budget: try .init(memoryHeadroomBytes: 1_000)
        )
        .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
        let fits = fake(estimatedMemoryBytes: 2_000)
        let admittedResult = try await admitted(fits, thermal: .nominal, memory: 3_000)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic."))

        XCTAssertEqual(refused.abstention, .resourceLimit)
        XCTAssertEqual(refused.admission?.requiredMemoryBytes, 4_000)
        XCTAssertEqual(refused.admission?.availableMemoryBytes, 3_000)
        XCTAssertEqual(tooLarge.streamCallCount, 0)
        XCTAssertEqual(refusedForHeadroom.abstention, .resourceLimit)
        XCTAssertEqual(admittedResult.finishReason, .stop)
        XCTAssertEqual(admittedResult.admission?.decision, .admitted)
    }

    func testUnknownMemoryValuesAndExplicitRequirementsAreHonoured() async throws {
        let unknownAvailable = try await admitted(fake(estimatedMemoryBytes: 4_000), thermal: .nominal, memory: nil)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
        let unknownEstimate = try await admitted(fake(), thermal: .nominal, memory: 1)
            .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
        let explicit = try await admitted(fake(), thermal: .nominal, memory: 1_000, budget: try .init(memoryRequirement: .bytes(2_000)))
            .generate(OpenMedGenerationRequest(prompt: "Synthetic."))
        let resident = try await admitted(
            fake(estimatedMemoryBytes: 4_000),
            thermal: .nominal,
            memory: 1,
            budget: try .init(memoryRequirement: .notChecked)
        )
        .generate(OpenMedGenerationRequest(prompt: "Synthetic."))

        XCTAssertEqual(unknownAvailable.finishReason, .stop)
        XCTAssertEqual(unknownEstimate.finishReason, .stop)
        XCTAssertNil(unknownEstimate.admission?.availableMemoryBytes, "memory is not read without a need")
        XCTAssertEqual(explicit.abstention, .resourceLimit)
        XCTAssertEqual(resident.finishReason, .stop)
    }

    func testAdmissionOutcomesCarryNoPromptText() async throws {
        let runtime = fake(chunks: ["Synthetic ", "answer."])
        let request = OpenMedGenerationRequest(
            prompt: "Patient note \(Self.sentinel)",
            releasePolicy: .visibleAfterReasoning
        )
        let gate = admitted(runtime, thermal: .fair, memory: 10_000, budget: try .init(fairMaxOutputTokens: 8))
        var events: [OpenMedGenerationEvent] = []
        for try await event in gate.stream(request) {
            events.append(event)
        }
        let record = gate.admission(for: request)
        guard case .final(let result) = events.last else { return XCTFail("missing final event") }
        let encoded = try String(decoding: JSONEncoder().encode(record), as: UTF8.self)
        var dumped = ""
        dump(record, to: &dumped)

        XCTAssertEqual(events.count, 3, "deltas pass through admission unchanged")
        for rendering in [record.description, String(reflecting: record), encoded, dumped, result.description] {
            XCTAssertFalse(rendering.contains(Self.sentinel))
            XCTAssertFalse(rendering.contains("Patient note"))
        }
        XCTAssertEqual(
            try JSONDecoder().decode(OpenMedGenerativeAdmissionRecord.self, from: Data(encoded.utf8)),
            record
        )
        XCTAssertTrue(result.description.contains("admission: admitted"))
    }

    func testBudgetRejectsOutOfRangeValues() {
        XCTAssertThrowsError(try OpenMedGenerativeAdmissionBudget(fairMaxOutputTokens: 0))
        XCTAssertThrowsError(try OpenMedGenerativeAdmissionBudget(memoryRequirement: .bytes(-1)))
        XCTAssertThrowsError(try OpenMedGenerativeAdmissionBudget(memoryHeadroomBytes: -1)) { error in
            XCTAssertEqual(error as? OpenMedGenerativeAdmissionError, .invalidBudget)
            XCTAssertEqual(error.localizedDescription, "invalid_budget")
        }
    }

    func testReleaseAndMetadataPassThrough() async {
        let runtime = fake(estimatedMemoryBytes: 1_024)
        let gate = admitted(runtime, thermal: .nominal)
        await gate.release()

        XCTAssertEqual(runtime.releaseCallCount, 1)
        XCTAssertEqual(gate.metadata, runtime.metadata)
    }

    func testCancellationPassesThroughAsCancelled() async throws {
        let paused = GenerativeTestSignal()
        let resume = GenerativeTestSignal()
        let runtime = OpenMedFakeGenerativeRuntime(chunks: ["a", "b", "c"]) { index in
            guard index == 1 else { return }
            paused.fire()
            await resume.wait()
        }
        let gate = admitted(runtime, thermal: .nominal)
        let caller = Task { try await gate.generate(OpenMedGenerationRequest(prompt: "Synthetic.")) }

        await paused.wait()
        caller.cancel()
        let result = try await caller.value
        resume.fire()

        XCTAssertEqual(result.finishReason, .cancelled)
        XCTAssertNil(result.text)
    }
}
