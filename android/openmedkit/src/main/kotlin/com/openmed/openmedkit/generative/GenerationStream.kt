package com.openmed.openmedkit.generative

import com.openmed.openmedkit.multimodal.AbstentionReason
import com.openmed.openmedkit.util.SafeLog
import com.openmed.openmedkit.util.SafeLogGeneration
import com.openmed.openmedkit.util.SafeLogOperation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.flow

/** How a runtime's decode loop ended; the stream driver turns it into a result. */
internal sealed class GenerationEnding {
    /** Finished with [reason]; `stop` and `length` keep the accumulated text. */
    data class Finish(val reason: FinishReason) : GenerationEnding()

    /** Declined to answer with [reason]. */
    data class Abstain(val reason: AbstentionReason) : GenerationEnding()
}

/**
 * Receives text from one run's decode loop and applies the release policy and
 * the output ceilings. Under [ReleasePolicy.HOLD_UNTIL_VALIDATED] text is
 * accumulated but never emitted before the final event.
 */
internal class GenerationProducer(
    private val request: GenerationRequest,
    private val collector: FlowCollector<GenerationEvent>,
) {
    private val text = StringBuilder()
    private var bytes = 0

    /** Output tokens accepted so far. */
    var tokens: Int = 0
        private set

    /** True once a ceiling refused text; the decode loop must then stop. */
    var limitReached: Boolean = false
        private set

    /**
     * Offers newly decoded visible text counted as [tokenCount] tokens. Returns
     * `false` when the token or byte ceiling refuses it; the loop must stop and
     * finish with [FinishReason.LENGTH].
     */
    suspend fun offer(chunk: String, tokenCount: Int = 1): Boolean {
        if (limitReached) return false
        val chunkBytes = utf8Size(chunk)
        if (tokens + tokenCount > request.maxOutputTokens ||
            bytes + chunkBytes > request.maxOutputBytes
        ) {
            limitReached = true
            return false
        }
        tokens += tokenCount
        bytes += chunkBytes
        text.append(chunk)
        if (request.releasePolicy == ReleasePolicy.VISIBLE_AFTER_REASONING && chunk.isNotEmpty()) {
            collector.emit(GenerationEvent.Delta(chunk))
        }
        return true
    }

    fun result(
        ending: GenerationEnding,
        metadata: GenerativeRuntimeMetadata,
        promptTokens: Int,
    ): GenerationResult = when (ending) {
        is GenerationEnding.Abstain -> GenerationResult.abstained(
            reason = ending.reason,
            runtime = metadata,
            promptTokens = promptTokens,
        )
        is GenerationEnding.Finish -> if (ending.reason.carriesText) {
            GenerationResult(
                runtime = metadata,
                finishReason = ending.reason,
                promptTokens = promptTokens,
                outputTokens = tokens,
                text = text.toString(),
            )
        } else if (ending.reason == FinishReason.ABSTAINED) {
            throw GenerativeRuntimeException(GenerativeRuntimeError.INVALID_RESULT)
        } else {
            GenerationResult.stopped(
                reason = ending.reason,
                runtime = metadata,
                promptTokens = promptTokens,
            )
        }
    }
}

/**
 * Builds a contract-conforming event flow around one run's decode loop.
 *
 * [open] acquires native resources; they are closed in `finally` whether the run
 * finishes, fails or is cancelled. Coroutine cancellation, including a collector
 * that stops early, records a value-free `cancelled` outcome through [SafeLog]
 * and rethrows. Exactly one [GenerationEvent.Final] ends a completed run.
 */
internal fun generationFlow(
    request: GenerationRequest,
    metadata: GenerativeRuntimeMetadata,
    promptTokens: Int,
    open: () -> AutoCloseable,
    decode: suspend GenerationProducer.() -> GenerationEnding,
): Flow<GenerationEvent> = flow {
    var outcome: GenerationResult? = null
    val resources = open()
    try {
        val producer = GenerationProducer(request = request, collector = this)
        val result = producer.result(
            ending = producer.decode(),
            metadata = metadata,
            promptTokens = promptTokens,
        )
        outcome = result
        emit(GenerationEvent.Final(result))
    } catch (cancellation: CancellationException) {
        if (outcome == null) {
            outcome = GenerationResult.stopped(
                reason = FinishReason.CANCELLED,
                runtime = metadata,
                promptTokens = promptTokens,
            )
        }
        throw cancellation
    } finally {
        resources.close()
        outcome?.let { recordGeneration(request = request, result = it) }
    }
}

private fun recordGeneration(request: GenerationRequest, result: GenerationResult) {
    SafeLog.record(
        operation = SafeLogOperation.GENERATE,
        spans = emptyList(),
        generation = SafeLogGeneration(
            backend = result.runtime.backend.wireName,
            releasePolicy = request.releasePolicy.wireName,
            finishReason = result.finishReason.wireName,
            promptTokens = result.promptTokens,
            outputTokens = result.outputTokens,
            outputBytes = result.outputBytes,
        ),
    )
}
