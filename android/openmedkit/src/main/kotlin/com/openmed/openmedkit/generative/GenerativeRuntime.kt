package com.openmed.openmedkit.generative

import com.openmed.openmedkit.OpenMedCodedError
import com.openmed.openmedkit.OpenMedErrorCode
import com.openmed.openmedkit.multimodal.AbstentionReason
import com.openmed.openmedkit.util.sha256Hex
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.isActive

/**
 * Closed generation completion vocabulary. [wireName] equals the Python
 * `openmed.core.generative` `FinishReason` value.
 */
enum class FinishReason(val wireName: String) {
    /** The model ended its answer. The result carries text. */
    STOP("stop"),

    /** The output token or byte ceiling ended the run. The result carries text. */
    LENGTH("length"),

    /** The caller cancelled the run. No text is released. */
    CANCELLED("cancelled"),

    /** A deadline ended the run. No text is released. */
    DEADLINE_EXCEEDED("deadline_exceeded"),

    /** A memory or compute budget refused or ended the run. No text is released. */
    BUDGET_EXCEEDED("budget_exceeded"),

    /** The runtime declined to answer; see [GenerationResult.abstention]. */
    ABSTAINED("abstained"),
    ;

    /** True when a result with this reason carries generated text. */
    val carriesText: Boolean get() = this == STOP || this == LENGTH

    companion object {
        /** Return the reason for a wire name, or `null` for an unknown name. */
        fun fromWireName(name: String): FinishReason? = entries.firstOrNull { it.wireName == name }
    }
}

/**
 * When streamed text may reach the caller. [wireName] equals the Python
 * `ReleasePolicy` value.
 */
enum class ReleasePolicy(val wireName: String) {
    /** Structured tasks: no partial text; the text arrives only in the final result. */
    HOLD_UNTIL_VALIDATED("hold_until_validated"),

    /** Chat and reasoning: visible text streams as deltas once hidden reasoning ends. */
    VISIBLE_AFTER_REASONING("visible_after_reasoning"),
    ;

    companion object {
        /** Return the policy for a wire name, or `null` for an unknown name. */
        fun fromWireName(name: String): ReleasePolicy? = entries.firstOrNull { it.wireName == name }
    }
}

/** Local runtime families. [wireName] equals the Python `GenerativeBackend` value. */
enum class GenerativeBackend(val wireName: String) {
    MLX("mlx"),
    COREML("coreml"),
    ONNX("onnx"),
    TORCH("torch"),
    LLAMA_CPP("llama_cpp"),
    FOUNDATION_MODELS("foundation_models"),
    SYNTHETIC("synthetic"),
    ;

    companion object {
        /** Return the backend for a wire name, or `null` for an unknown name. */
        fun fromWireName(name: String): GenerativeBackend? =
            entries.firstOrNull { it.wireName == name }
    }
}

/** Closed, value-free reasons a generative contract check fails. */
enum class GenerativeRuntimeError(val code: String, val errorCode: OpenMedErrorCode) {
    /** A request field is outside its documented bounds. */
    INVALID_REQUEST("generation_request_invalid", OpenMedErrorCode.INPUT_ERROR),

    /** Runtime metadata is not local-only, needs the network or has a bad digest. */
    INVALID_METADATA("generation_metadata_invalid", OpenMedErrorCode.CONFIGURATION_ERROR),

    /** A result breaks the finish-reason, text or token invariants. */
    INVALID_RESULT("generation_result_invalid", OpenMedErrorCode.INFERENCE_ERROR),

    /** A result exceeds the request's output token or byte ceiling. */
    OUTPUT_LIMIT_EXCEEDED("generation_output_limit_exceeded", OpenMedErrorCode.BUDGET_EXCEEDED),

    /** A stream ended without its final event. */
    MISSING_FINAL_EVENT("generation_missing_final_event", OpenMedErrorCode.INFERENCE_ERROR),
}

/**
 * A generative contract failure. The message is the fixed [GenerativeRuntimeError.code];
 * it never carries prompts, generated text or runtime exception text.
 */
class GenerativeRuntimeException(
    val error: GenerativeRuntimeError,
) : IllegalArgumentException(error.code), OpenMedCodedError {
    override val errorCode: OpenMedErrorCode get() = error.errorCode
}

/** Roles of a [GenerationMessage]. [wireName] equals the Python role name. */
enum class GenerationRole(val wireName: String) {
    SYSTEM("system"),
    USER("user"),
    ASSISTANT("assistant"),
}

/**
 * One protected message. [content] may hold PHI and is untrusted data;
 * [toString] prints only the role and the content's UTF-8 size.
 */
class GenerationMessage(
    val role: GenerationRole,
    val content: String,
) {
    override fun equals(other: Any?): Boolean =
        other is GenerationMessage && other.role == role && other.content == content

    override fun hashCode(): Int = 31 * role.hashCode() + content.hashCode()

    override fun toString(): String =
        "GenerationMessage(role=${role.wireName}, contentBytes=${utf8Size(content)})"
}

/**
 * A protected, bounded generation request.
 *
 * Messages and stop sequences are protected; [toString] prints only counts,
 * limits and policy codes. Construction refuses out-of-range values with
 * [GenerativeRuntimeException] ([GenerativeRuntimeError.INVALID_REQUEST]).
 *
 * @property messages Protected messages in order; at least one.
 * @property maxOutputTokens Output token ceiling, 1 to [MAX_TOKENS].
 * @property maxOutputBytes Output UTF-8 byte ceiling, 1 to [MAX_TEXT_BYTES].
 * @property seed Optional sampling seed, 0 to 2^32 - 1, for seeded runtimes.
 * @property stop Protected, non-empty stop sequences.
 * @property deterministic Whether the runtime must decode greedily where it can.
 * @property releasePolicy When streamed text may reach the caller. Structured tasks
 *   keep the default, [ReleasePolicy.HOLD_UNTIL_VALIDATED].
 * @property language BCP 47 language of the source text, or `null` when unknown.
 */
class GenerationRequest(
    messages: List<GenerationMessage>,
    val maxOutputTokens: Int = DEFAULT_MAX_OUTPUT_TOKENS,
    val maxOutputBytes: Int = DEFAULT_MAX_OUTPUT_BYTES,
    val seed: Long? = null,
    stop: List<String> = emptyList(),
    val deterministic: Boolean = true,
    val releasePolicy: ReleasePolicy = ReleasePolicy.HOLD_UNTIL_VALIDATED,
    val language: String? = null,
) {
    val messages: List<GenerationMessage> = messages.toList()
    val stop: List<String> = stop.toList()

    /**
     * Creates a single-turn request from one protected user prompt.
     */
    constructor(
        prompt: String,
        maxOutputTokens: Int = DEFAULT_MAX_OUTPUT_TOKENS,
        maxOutputBytes: Int = DEFAULT_MAX_OUTPUT_BYTES,
        releasePolicy: ReleasePolicy = ReleasePolicy.HOLD_UNTIL_VALIDATED,
        language: String? = null,
    ) : this(
        messages = listOf(GenerationMessage(role = GenerationRole.USER, content = prompt)),
        maxOutputTokens = maxOutputTokens,
        maxOutputBytes = maxOutputBytes,
        releasePolicy = releasePolicy,
        language = language,
    )

    init {
        val promptBytes = this.messages.sumOf { utf8Size(it.content).toLong() }
        requireGenerative(
            this.messages.isNotEmpty() &&
                this.messages.size <= MAX_MESSAGES &&
                this.messages.none { it.content.isEmpty() } &&
                promptBytes <= MAX_TEXT_BYTES &&
                maxOutputTokens in 1..MAX_TOKENS &&
                maxOutputBytes in 1..MAX_TEXT_BYTES &&
                (seed == null || seed in 0L..MAX_SEED) &&
                this.stop.size <= MAX_STOP_SEQUENCES &&
                this.stop.all { it.isNotEmpty() && utf8Size(it) <= MAX_STOP_BYTES } &&
                (language == null || LANGUAGE_TAG.matches(language)),
            GenerativeRuntimeError.INVALID_REQUEST,
        )
    }

    /** Total UTF-8 size of all message contents. A count, safe to log. */
    val promptBytes: Int get() = messages.sumOf { utf8Size(it.content) }

    override fun equals(other: Any?): Boolean =
        other is GenerationRequest &&
            other.messages == messages &&
            other.maxOutputTokens == maxOutputTokens &&
            other.maxOutputBytes == maxOutputBytes &&
            other.seed == seed &&
            other.stop == stop &&
            other.deterministic == deterministic &&
            other.releasePolicy == releasePolicy &&
            other.language == language

    override fun hashCode(): Int = listOf(
        messages, maxOutputTokens, maxOutputBytes, seed, stop, deterministic, releasePolicy,
        language,
    ).hashCode()

    override fun toString(): String =
        "GenerationRequest(messages=${messages.size}, promptBytes=$promptBytes, " +
            "maxOutputTokens=$maxOutputTokens, maxOutputBytes=$maxOutputBytes, " +
            "seeded=${seed != null}, stopSequences=${stop.size}, " +
            "deterministic=$deterministic, releasePolicy=${releasePolicy.wireName}, " +
            "language=${language ?: "unknown"})"

    companion object {
        /** Default output token ceiling. */
        const val DEFAULT_MAX_OUTPUT_TOKENS: Int = 512

        /** Default output byte ceiling (UTF-8). */
        const val DEFAULT_MAX_OUTPUT_BYTES: Int = 65_536

        /** Largest token count any request or result may name. */
        const val MAX_TOKENS: Int = 131_072

        /** Largest prompt or output size in UTF-8 bytes. */
        const val MAX_TEXT_BYTES: Int = 1_048_576

        private const val MAX_MESSAGES = 256
        private const val MAX_STOP_SEQUENCES = 64
        private const val MAX_STOP_BYTES = 1_024
        private const val MAX_SEED = 4_294_967_295L
        private val LANGUAGE_TAG = Regex("[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8}){0,4}")
    }
}

/**
 * Pinned declaration of a local runtime. It is not a qualification certificate.
 *
 * [localOnly] must be `true` and [requiresNetwork] `false`: no hosted backend or
 * cloud fallback can be declared. Digests are lowercase SHA-256 hex.
 */
data class GenerativeRuntimeMetadata(
    val backend: GenerativeBackend,
    val modelDigest: String,
    val tokenizerDigest: String,
    val localOnly: Boolean = true,
    val requiresNetwork: Boolean = false,
) {
    init {
        requireGenerative(
            localOnly && !requiresNetwork &&
                SHA256.matches(modelDigest) && SHA256.matches(tokenizerDigest),
            GenerativeRuntimeError.INVALID_METADATA,
        )
    }

    private companion object {
        val SHA256 = Regex("[0-9a-f]{64}")
    }
}

/**
 * Protected generated text, or a text-free outcome.
 *
 * `stop` and `length` results carry [text]. `cancelled`, `deadline_exceeded`,
 * `budget_exceeded` and `abstained` results carry no text and zero output tokens,
 * and only `abstained` names an [abstention] code. [toString] prints codes and
 * counts only. Every result needs human review before any clinical use.
 *
 * @property runtime The producing runtime's pinned declaration.
 * @property finishReason Why the run ended.
 * @property promptTokens Prompt tokens the runtime reported.
 * @property outputTokens Output tokens the runtime reported.
 * @property text Protected generated text, or `null` for text-free outcomes.
 * @property abstention The abstention code; present exactly for `abstained`.
 */
class GenerationResult(
    val runtime: GenerativeRuntimeMetadata,
    val finishReason: FinishReason,
    val promptTokens: Int = 0,
    val outputTokens: Int = 0,
    val text: String? = null,
    val abstention: AbstentionReason? = null,
) {
    init {
        val textValid = if (finishReason.carriesText) {
            text != null && utf8Size(text) <= GenerationRequest.MAX_TEXT_BYTES
        } else {
            text == null && outputTokens == 0
        }
        requireGenerative(
            textValid &&
                promptTokens in 0..GenerationRequest.MAX_TOKENS &&
                outputTokens in 0..GenerationRequest.MAX_TOKENS &&
                (finishReason == FinishReason.ABSTAINED) == (abstention != null),
            GenerativeRuntimeError.INVALID_RESULT,
        )
    }

    /** Generated output size in UTF-8 bytes. A count, safe to log. */
    val outputBytes: Int get() = text?.let(::utf8Size) ?: 0

    /** Lowercase SHA-256 of [text], or `null` without text. */
    val outputSha256: String? get() = text?.let(::sha256Hex)

    /** Always `true`: generated output is a draft for human review. */
    val reviewRequired: Boolean get() = true

    override fun equals(other: Any?): Boolean =
        other is GenerationResult &&
            other.runtime == runtime &&
            other.finishReason == finishReason &&
            other.promptTokens == promptTokens &&
            other.outputTokens == outputTokens &&
            other.text == text &&
            other.abstention == abstention

    override fun hashCode(): Int =
        listOf(runtime, finishReason, promptTokens, outputTokens, text, abstention).hashCode()

    override fun toString(): String =
        "GenerationResult(finishReason=${finishReason.wireName}, " +
            "promptTokens=$promptTokens, outputTokens=$outputTokens, " +
            "outputBytes=$outputBytes, abstention=${abstention?.code ?: "none"}, " +
            "backend=${runtime.backend.wireName}, reviewRequired=true)"

    companion object {
        /**
         * A text-free `cancelled`, `deadline_exceeded` or `budget_exceeded` result.
         * Any other reason is recorded as `cancelled`.
         */
        fun stopped(
            reason: FinishReason,
            runtime: GenerativeRuntimeMetadata,
            promptTokens: Int = 0,
        ): GenerationResult = GenerationResult(
            runtime = runtime,
            finishReason = when (reason) {
                FinishReason.DEADLINE_EXCEEDED, FinishReason.BUDGET_EXCEEDED -> reason
                else -> FinishReason.CANCELLED
            },
            promptTokens = promptTokens,
        )

        /** A text-free `abstained` result with its abstention code. */
        fun abstained(
            reason: AbstentionReason,
            runtime: GenerativeRuntimeMetadata,
            promptTokens: Int = 0,
        ): GenerationResult = GenerationResult(
            runtime = runtime,
            finishReason = FinishReason.ABSTAINED,
            promptTokens = promptTokens,
            abstention = reason,
        )
    }
}

/** One event of a streamed run. */
sealed class GenerationEvent {
    /**
     * Newly visible protected text. Emitted only under
     * [ReleasePolicy.VISIBLE_AFTER_REASONING]; [toString] prints its size only.
     */
    class Delta(val text: String) : GenerationEvent() {
        override fun equals(other: Any?): Boolean = other is Delta && other.text == text

        override fun hashCode(): Int = text.hashCode()

        override fun toString(): String = "Delta(bytes=${utf8Size(text)})"
    }

    /** The single terminal event of a run. Nothing follows it. */
    class Final(val result: GenerationResult) : GenerationEvent() {
        override fun equals(other: Any?): Boolean = other is Final && other.result == result

        override fun hashCode(): Int = result.hashCode()

        override fun toString(): String = "Final($result)"
    }
}

/**
 * A local generative runtime: Maple ONNX, a llama.cpp build or a test fake.
 *
 * Contract rules every implementation follows:
 *
 * - [stream] returns a cold [Flow] that emits [GenerationEvent.Delta] events only
 *   under [ReleasePolicy.VISIBLE_AFTER_REASONING] and ends with exactly one
 *   [GenerationEvent.Final]; nothing follows it.
 * - Coroutine cancellation is the `cancelled` finish reason. Cancelling the
 *   collector, or dropping the flow early (`first`, `take`), stops decoding before
 *   the next step, releases native resources in `finally`, records a value-free
 *   `cancelled` outcome through the internal SafeLog boundary and emits nothing
 *   more. The [kotlinx.coroutines.CancellationException] still propagates.
 * - Errors, logs and `toString` output are value-free; generated text appears only
 *   in [GenerationEvent.Delta.text] and [GenerationResult.text].
 * - The runtime never downloads, logs or sends request content anywhere, and its
 *   output never triggers a clinical action without human review.
 */
interface GenerativeRuntime {
    /** The pinned local-only declaration, read without I/O. */
    val metadata: GenerativeRuntimeMetadata

    /** Streams the events of one run. */
    fun stream(request: GenerationRequest): Flow<GenerationEvent>

    /**
     * Runs one request to completion and returns its final result.
     *
     * The default implementation collects [stream] and checks the final result
     * against [metadata] and the request's output ceilings. When the calling
     * coroutine is cancelled it returns a text-free `cancelled` result instead
     * of throwing; the caller's job stays cancelled, so its next suspension
     * point throws [kotlinx.coroutines.CancellationException].
     *
     * @throws GenerativeRuntimeException when the stream ends without a final event
     *   or the result breaks the request's limits.
     */
    suspend fun generate(request: GenerationRequest): GenerationResult =
        collectGenerationResult(runtime = this, request = request)
}

/** Collects [GenerativeRuntime.stream] into its final result; see [GenerativeRuntime.generate]. */
internal suspend fun collectGenerationResult(
    runtime: GenerativeRuntime,
    request: GenerationRequest,
): GenerationResult {
    val metadata = runtime.metadata
    var final: GenerationResult? = null
    try {
        runtime.stream(request).collect { event ->
            if (event is GenerationEvent.Final) final = event.result
        }
    } catch (cancellation: CancellationException) {
        if (currentCoroutineContext().isActive) throw cancellation
        return final ?: GenerationResult.stopped(
            reason = FinishReason.CANCELLED,
            runtime = metadata,
        )
    }
    val result = final ?: throw GenerativeRuntimeException(GenerativeRuntimeError.MISSING_FINAL_EVENT)
    requireGenerative(result.runtime == metadata, GenerativeRuntimeError.INVALID_RESULT)
    requireGenerative(
        result.outputTokens <= request.maxOutputTokens &&
            result.outputBytes <= request.maxOutputBytes,
        GenerativeRuntimeError.OUTPUT_LIMIT_EXCEEDED,
    )
    return result
}

internal fun requireGenerative(condition: Boolean, error: GenerativeRuntimeError) {
    if (!condition) throw GenerativeRuntimeException(error)
}

internal fun utf8Size(value: String): Int = value.toByteArray(Charsets.UTF_8).size
