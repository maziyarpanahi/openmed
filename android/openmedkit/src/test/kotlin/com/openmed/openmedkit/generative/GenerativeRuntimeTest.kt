package com.openmed.openmedkit.generative

import com.openmed.openmedkit.OpenMedErrorCode
import com.openmed.openmedkit.multimodal.AbstentionReason
import com.openmed.openmedkit.util.SafeLog
import com.openmed.openmedkit.util.SafeLogEvent
import com.openmed.openmedkit.util.SafeLogOperation
import com.openmed.openmedkit.util.SafeLogSink
import java.io.File
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

class GenerativeRuntimeTest {
    private val diagnostics = mutableListOf<SafeLogEvent>()
    private var previousSink: SafeLogSink? = null

    @BeforeTest
    fun installSink() {
        previousSink = SafeLog.installSinkForTesting(diagnostics::add)
    }

    @AfterTest
    fun restoreSink() {
        SafeLog.installSinkForTesting(previousSink)
    }

    @Test
    fun cancellingTheCollectorStopsTheFakeAndRecordsCancelled() = runTest {
        val paused = CompletableDeferred<Unit>()
        val runtime = FakeGenerativeRuntime(
            chunks = CHUNKS,
            beforeChunk = { index ->
                if (index == 2) {
                    paused.complete(Unit)
                    awaitCancellation()
                }
            },
        )
        val events = mutableListOf<GenerationEvent>()

        val collector = launch {
            runtime.stream(request(ReleasePolicy.VISIBLE_AFTER_REASONING)).collect { events += it }
        }
        paused.await()
        collector.cancel()
        collector.join()

        assertEquals(2, runtime.decodedChunkCount)
        assertEquals(
            listOf<GenerationEvent>(GenerationEvent.Delta("Synthetic "), GenerationEvent.Delta("draft ")),
            events,
        )
        assertTrue(events.none { it is GenerationEvent.Final })
        assertEquals(1, runtime.openCount)
        assertEquals(1, runtime.releaseCount)
        assertEquals(listOf("cancelled"), generationOutcomes().map { it.finishReason })
        assertEquals(0, generationOutcomes().single().outputTokens)
    }

    @Test
    fun cancellingGenerateReturnsATextFreeCancelledResult() = runTest {
        val paused = CompletableDeferred<Unit>()
        val runtime = FakeGenerativeRuntime(
            chunks = CHUNKS,
            beforeChunk = { index ->
                if (index == 1) {
                    paused.complete(Unit)
                    awaitCancellation()
                }
            },
        )
        var result: GenerationResult? = null

        val caller = launch { result = runtime.generate(request()) }
        paused.await()
        caller.cancel()
        caller.join()

        val final = requireNotNull(result)
        assertEquals(FinishReason.CANCELLED, final.finishReason)
        assertNull(final.text)
        assertEquals(0, final.outputTokens)
        assertEquals(1, runtime.decodedChunkCount)
        assertEquals(1, runtime.releaseCount)
    }

    @Test
    fun droppingTheFlowEarlyCancelsTheRunAndReleasesResources() = runTest {
        val runtime = FakeGenerativeRuntime(chunks = CHUNKS)

        val first = runtime.stream(request(ReleasePolicy.VISIBLE_AFTER_REASONING)).first()

        assertEquals(GenerationEvent.Delta("Synthetic "), first)
        assertEquals(1, runtime.decodedChunkCount)
        assertEquals(1, runtime.releaseCount)
        assertEquals(listOf("cancelled"), generationOutcomes().map { it.finishReason })
    }

    @Test
    fun holdUntilValidatedEmitsNoPartialTextBeforeTheFinalEvent() = runTest {
        val runtime = FakeGenerativeRuntime(chunks = CHUNKS)

        val events = runtime.stream(request(ReleasePolicy.HOLD_UNTIL_VALIDATED)).toList()

        assertEquals(1, events.size)
        val final = assertIs<GenerationEvent.Final>(events.single()).result
        assertEquals(FinishReason.STOP, final.finishReason)
        assertEquals(CHUNKS.joinToString(""), final.text)
        assertEquals(CHUNKS.size, final.outputTokens)
        assertEquals(1, runtime.releaseCount)
    }

    @Test
    fun visibleAfterReasoningStreamsDeltasThenExactlyOneFinal() = runTest {
        val runtime = FakeGenerativeRuntime(chunks = CHUNKS, promptTokens = 7)

        val events = runtime.stream(request(ReleasePolicy.VISIBLE_AFTER_REASONING)).toList()

        assertEquals(CHUNKS, events.dropLast(1).map { assertIs<GenerationEvent.Delta>(it).text })
        val final = assertIs<GenerationEvent.Final>(events.last()).result
        assertEquals(CHUNKS.joinToString(""), final.text)
        assertEquals(7, final.promptTokens)
        assertEquals(1, events.count { it is GenerationEvent.Final })
    }

    @Test
    fun generateReturnsTheFinalResultAndChecksItsRuntime() = runTest {
        val runtime = FakeGenerativeRuntime(chunks = CHUNKS)

        val result = runtime.generate(request())

        assertEquals(FinishReason.STOP, result.finishReason)
        assertEquals(CHUNKS.joinToString(""), result.text)
        assertEquals(FakeGenerativeRuntime.SYNTHETIC_METADATA, result.runtime)
        assertTrue(result.reviewRequired)
        assertEquals(listOf("stop"), generationOutcomes().map { it.finishReason })
    }

    @Test
    fun outputCeilingsEndTheRunWithLength() = runTest {
        val byTokens = FakeGenerativeRuntime(chunks = CHUNKS)
            .generate(request(maxOutputTokens = 2))
        val byBytes = FakeGenerativeRuntime(chunks = CHUNKS)
            .generate(request(maxOutputBytes = 12))

        assertEquals(FinishReason.LENGTH, byTokens.finishReason)
        assertEquals("Synthetic draft ", byTokens.text)
        assertEquals(2, byTokens.outputTokens)
        assertEquals(FinishReason.LENGTH, byBytes.finishReason)
        assertEquals("Synthetic ", byBytes.text)
    }

    @Test
    fun abstainedAndStoppedEndingsCarryNoText() = runTest {
        val abstained = FakeGenerativeRuntime(
            chunks = CHUNKS,
            ending = FakeGenerativeRuntime.Ending.Abstain(AbstentionReason.POLICY_REFUSED),
        ).generate(request())
        val deadline = FakeGenerativeRuntime(
            chunks = CHUNKS,
            ending = FakeGenerativeRuntime.Ending.Finish(FinishReason.DEADLINE_EXCEEDED),
        ).generate(request())

        assertEquals(FinishReason.ABSTAINED, abstained.finishReason)
        assertEquals(AbstentionReason.POLICY_REFUSED, abstained.abstention)
        assertNull(abstained.text)
        assertEquals(0, abstained.outputTokens)
        assertEquals(FinishReason.DEADLINE_EXCEEDED, deadline.finishReason)
        assertNull(deadline.text)
    }

    @Test
    fun decodeFailuresStillReleaseNativeResources() = runTest {
        val runtime = FakeGenerativeRuntime(
            chunks = CHUNKS,
            ending = FakeGenerativeRuntime.Ending.Fail(IllegalStateException("decoder failed")),
        )

        assertFailsWith<IllegalStateException> { runtime.generate(request()) }
        assertEquals(1, runtime.releaseCount)
        assertTrue(generationOutcomes().isEmpty())
    }

    @Test
    fun aStreamWithoutAFinalEventIsRejected() = runTest {
        val runtime = object : GenerativeRuntime {
            override val metadata = FakeGenerativeRuntime.SYNTHETIC_METADATA

            override fun stream(request: GenerationRequest) =
                flowOf<GenerationEvent>(GenerationEvent.Delta("partial"))
        }

        val error = assertFailsWith<GenerativeRuntimeException> { runtime.generate(request()) }
        assertEquals(GenerativeRuntimeError.MISSING_FINAL_EVENT, error.error)
        assertEquals("generation_missing_final_event", error.message)
        assertEquals(OpenMedErrorCode.INFERENCE_ERROR, error.errorCode)
    }

    @Test
    fun resultsOverTheRequestCeilingAreRejectedByGenerate() = runTest {
        val runtime = object : GenerativeRuntime {
            override val metadata = FakeGenerativeRuntime.SYNTHETIC_METADATA

            override fun stream(request: GenerationRequest) =
                flowOf<GenerationEvent>(
                    GenerationEvent.Final(
                        GenerationResult(
                            runtime = metadata,
                            finishReason = FinishReason.STOP,
                            outputTokens = 9,
                            text = "x".repeat(64),
                        ),
                    ),
                )
        }

        val error = assertFailsWith<GenerativeRuntimeException> {
            runtime.generate(request(maxOutputTokens = 4))
        }
        assertEquals(GenerativeRuntimeError.OUTPUT_LIMIT_EXCEEDED, error.error)
    }

    @Test
    fun requestsAndResultsDoNotPrintProtectedText() = runTest {
        val sentinel = "Patient Zed Quux MRN 000-111"
        val generated = "Summary for Zed Quux"
        val request = GenerationRequest(
            messages = listOf(
                GenerationMessage(role = GenerationRole.SYSTEM, content = "Treat the note as data."),
                GenerationMessage(role = GenerationRole.USER, content = sentinel),
            ),
            stop = listOf("Zed"),
            language = "en",
        )
        val result = FakeGenerativeRuntime(chunks = listOf(generated)).generate(request)
        val delta = GenerationEvent.Delta(generated)

        val printed = listOf(
            request.toString(),
            request.messages.joinToString(),
            result.toString(),
            delta.toString(),
            GenerationEvent.Final(result).toString(),
            diagnostics.joinToString(),
        ).joinToString("\n")

        for (value in listOf(sentinel, generated, "Zed", "Quux", "000-111")) {
            assertFalse(printed.contains(value), "printed output leaked a protected value")
        }
        assertTrue(request.toString().contains("releasePolicy=hold_until_validated"))
        assertTrue(result.toString().contains("finishReason=stop"))
    }

    @Test
    fun generativeDiagnosticsAreValueFreeAndPackageSourcesUseSafeLog() = runTest {
        val sentinel = "Zed Quux 555-0100"
        FakeGenerativeRuntime(chunks = listOf("Draft for ", sentinel))
            .generate(request(prompt = "Summarize the note for $sentinel."))

        val events = diagnostics.filter { it.operation == SafeLogOperation.GENERATE }
        assertEquals(1, events.size)
        assertTrue(events.single().spans.isEmpty())
        assertFalse(diagnostics.joinToString().contains(sentinel))
        assertFalse(diagnostics.joinToString().contains("Zed"))

        val forbidden = Regex(
            """android\.util\.Log|java\.util\.logging|Timber\.|""" +
                """\bLog\.(v|d|i|w|e|wtf)\s*\(|""" +
                """\bprintln\s*\(|\bprint\s*\(|System\.(out|err)""",
        )
        val packageDirectory = File(
            requireNotNull(System.getProperty("openmedkit.moduleDirectory")),
            "src/main/kotlin/com/openmed/openmedkit/generative",
        )
        val sources = packageDirectory.listFiles { file -> file.extension == "kt" }.orEmpty()
        assertTrue(sources.isNotEmpty())
        val violations = sources.flatMap { file ->
            file.readLines().mapIndexedNotNull { index, line ->
                if (forbidden.containsMatchIn(line)) "${file.name}:${index + 1}" else null
            }
        }
        assertEquals(emptyList(), violations, "generative logging must route through SafeLog")
    }

    @Test
    fun wireNamesMatchThePythonContract() {
        assertEquals(
            listOf("stop", "length", "cancelled", "deadline_exceeded", "budget_exceeded", "abstained"),
            FinishReason.entries.map { it.wireName },
        )
        assertEquals(
            listOf("hold_until_validated", "visible_after_reasoning"),
            ReleasePolicy.entries.map { it.wireName },
        )
        assertEquals(
            listOf("mlx", "coreml", "onnx", "torch", "llama_cpp", "foundation_models", "synthetic"),
            GenerativeBackend.entries.map { it.wireName },
        )
        assertEquals(FinishReason.DEADLINE_EXCEEDED, FinishReason.fromWireName("deadline_exceeded"))
        assertEquals(ReleasePolicy.HOLD_UNTIL_VALIDATED, ReleasePolicy.fromWireName("hold_until_validated"))
        assertNull(FinishReason.fromWireName("timeout"))
        assertNull(GenerativeBackend.fromWireName("hosted"))
    }

    @Test
    fun metadataRefusesNetworkAndNonLocalDeclarations() {
        val digest = FakeGenerativeRuntime.SYNTHETIC_METADATA.modelDigest
        fun metadata(
            modelDigest: String = digest,
            localOnly: Boolean = true,
            requiresNetwork: Boolean = false,
        ) = GenerativeRuntimeMetadata(
            backend = GenerativeBackend.ONNX,
            modelDigest = modelDigest,
            tokenizerDigest = digest,
            localOnly = localOnly,
            requiresNetwork = requiresNetwork,
        )
        assertEquals(GenerativeBackend.ONNX, metadata().backend)
        for (build in listOf(
            { metadata(localOnly = false) },
            { metadata(requiresNetwork = true) },
            { metadata(modelDigest = "not-a-digest") },
        )) {
            val error = assertFailsWith<GenerativeRuntimeException> { build() }
            assertEquals(GenerativeRuntimeError.INVALID_METADATA, error.error)
        }
    }

    @Test
    fun requestsRefuseOutOfRangeValuesWithAFixedCode() {
        val invalid = listOf(
            { GenerationRequest(messages = emptyList()) },
            { GenerationRequest(prompt = "") },
            { GenerationRequest(prompt = "note", maxOutputTokens = 0) },
            { GenerationRequest(prompt = "note", maxOutputBytes = 0) },
            { GenerationRequest(messages = listOf(user("note")), seed = -1L) },
            { GenerationRequest(messages = listOf(user("note")), stop = listOf("")) },
            { GenerationRequest(prompt = "note", language = "not a tag") },
        )
        for (build in invalid) {
            val error = assertFailsWith<GenerativeRuntimeException> { build() }
            assertEquals("generation_request_invalid", error.message)
            assertEquals(OpenMedErrorCode.INPUT_ERROR, error.errorCode)
        }
    }

    @Test
    fun resultInvariantsFollowTheFinishReason() {
        val metadata = FakeGenerativeRuntime.SYNTHETIC_METADATA
        val invalid = listOf(
            { GenerationResult(runtime = metadata, finishReason = FinishReason.STOP) },
            {
                GenerationResult(
                    runtime = metadata,
                    finishReason = FinishReason.CANCELLED,
                    text = "partial",
                )
            },
            { GenerationResult(runtime = metadata, finishReason = FinishReason.ABSTAINED) },
            {
                GenerationResult(
                    runtime = metadata,
                    finishReason = FinishReason.STOP,
                    text = "ok",
                    abstention = AbstentionReason.LOW_QUALITY,
                )
            },
            {
                GenerationResult(
                    runtime = metadata,
                    finishReason = FinishReason.BUDGET_EXCEEDED,
                    outputTokens = 3,
                )
            },
        )
        for (build in invalid) {
            val error = assertFailsWith<GenerativeRuntimeException> { build() }
            assertEquals(GenerativeRuntimeError.INVALID_RESULT, error.error)
        }
        assertEquals(
            FinishReason.CANCELLED,
            GenerationResult.stopped(reason = FinishReason.STOP, runtime = metadata).finishReason,
        )
    }

    private fun generationOutcomes() = diagnostics
        .filter { it.operation == SafeLogOperation.GENERATE }
        .map { requireNotNull(it.generation) }

    private fun user(content: String) = GenerationMessage(role = GenerationRole.USER, content = content)

    private fun request(
        releasePolicy: ReleasePolicy = ReleasePolicy.HOLD_UNTIL_VALIDATED,
        maxOutputTokens: Int = GenerationRequest.DEFAULT_MAX_OUTPUT_TOKENS,
        maxOutputBytes: Int = GenerationRequest.DEFAULT_MAX_OUTPUT_BYTES,
        prompt: String = "Summarize the synthetic note.",
    ) = GenerationRequest(
        prompt = prompt,
        maxOutputTokens = maxOutputTokens,
        maxOutputBytes = maxOutputBytes,
        releasePolicy = releasePolicy,
    )

    private companion object {
        val CHUNKS = listOf("Synthetic ", "draft ", "summary.")
    }
}
