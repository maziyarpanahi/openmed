package com.openmed.openmedkit.generative

import com.openmed.openmedkit.multimodal.AbstentionReason
import com.openmed.openmedkit.util.sha256Hex
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow

/**
 * A deterministic, offline [GenerativeRuntime] for tests and previews.
 *
 * It "decodes" [chunks] one token each, applies the request's release policy
 * and ceilings through the shared stream driver, and ends as [ending] says.
 * [beforeChunk] runs before each chunk with its index, so a test can pause or
 * cancel mid-stream. Every run opens a simulated native session that is closed
 * in `finally`; [releaseCount] counts those closes. It never loads a model,
 * reads files or touches the network.
 *
 * @property metadata Declaration reported by the fake; defaults to [SYNTHETIC_METADATA].
 */
class FakeGenerativeRuntime(
    chunks: List<String>,
    private val ending: Ending = Ending.Finish(FinishReason.STOP),
    private val promptTokens: Int = 0,
    override val metadata: GenerativeRuntimeMetadata = SYNTHETIC_METADATA,
    private val beforeChunk: suspend (index: Int) -> Unit = {},
) : GenerativeRuntime {
    private val chunks: List<String> = chunks.toList()
    private val streams = AtomicInteger(0)
    private val decoded = AtomicInteger(0)
    private val opened = AtomicInteger(0)
    private val released = AtomicInteger(0)

    /** How a fake run ends after its chunks. */
    sealed class Ending {
        /** Finish with [reason]; `stop` and `length` keep the decoded text. */
        class Finish(val reason: FinishReason) : Ending() {
            override fun toString(): String = "Finish(${reason.wireName})"
        }

        /** Abstain with [reason] after decoding. */
        class Abstain(val reason: AbstentionReason) : Ending() {
            override fun toString(): String = "Abstain(${reason.code})"
        }

        /** Throw [error] from the decode loop. */
        class Fail(val error: Throwable) : Ending() {
            override fun toString(): String = "Fail"
        }
    }

    /** Number of [stream] collections started. */
    val streamCallCount: Int get() = streams.get()

    /** Chunks decoded across all runs. */
    val decodedChunkCount: Int get() = decoded.get()

    /** Simulated native sessions opened. */
    val openCount: Int get() = opened.get()

    /** Simulated native sessions released; equals [openCount] once runs end. */
    val releaseCount: Int get() = released.get()

    override fun stream(request: GenerationRequest): Flow<GenerationEvent> = generationFlow(
        request = request,
        metadata = metadata,
        promptTokens = promptTokens,
        open = ::openSession,
    ) {
        for ((index, chunk) in chunks.withIndex()) {
            currentCoroutineContext().ensureActive()
            beforeChunk(index)
            currentCoroutineContext().ensureActive()
            decoded.incrementAndGet()
            if (!offer(chunk)) return@generationFlow GenerationEnding.Finish(FinishReason.LENGTH)
        }
        when (val end = ending) {
            is Ending.Finish -> GenerationEnding.Finish(end.reason)
            is Ending.Abstain -> GenerationEnding.Abstain(end.reason)
            is Ending.Fail -> throw end.error
        }
    }

    private fun openSession(): AutoCloseable {
        streams.incrementAndGet()
        opened.incrementAndGet()
        return AutoCloseable { released.incrementAndGet() }
    }

    override fun toString(): String =
        "FakeGenerativeRuntime(chunks=${chunks.size}, ending=$ending, " +
            "backend=${metadata.backend.wireName})"

    companion object {
        /** Synthetic declaration with digests of fixed placeholder strings. */
        val SYNTHETIC_METADATA: GenerativeRuntimeMetadata = GenerativeRuntimeMetadata(
            backend = GenerativeBackend.SYNTHETIC,
            modelDigest = sha256Hex("openmed-synthetic-generative-model"),
            tokenizerDigest = sha256Hex("openmed-synthetic-generative-tokenizer"),
        )
    }
}
