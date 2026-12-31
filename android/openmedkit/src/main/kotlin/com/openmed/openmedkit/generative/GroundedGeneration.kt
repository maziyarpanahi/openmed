package com.openmed.openmedkit.generative

import com.openmed.openmedkit.OpenMedCodedError
import com.openmed.openmedkit.OpenMedErrorCode
import com.openmed.openmedkit.UnicodeOffsetContract
import com.openmed.openmedkit.Utf16Span
import com.openmed.openmedkit.safety.OpenMedDisclaimer
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest

/**
 * Fixed, value-free reason codes for grounded-generation envelopes.
 *
 * Every [code] is a Python `GroundedGenerationError.reason_code` from
 * `openmed.clinical.grounded_generation`. The parser reports the code Python
 * reports for the same document; the shared vectors in
 * `tests/fixtures/parity/grounded_generation_v1.json` pin that. A code never
 * carries the rejected value, claim text or source text.
 */
enum class GroundedGenerationError(val code: String) {
    ABSTENTION_INVALID("abstention_invalid"),
    ABSTENTION_REQUIRED("abstention_required"),
    ABSTENTION_WITH_CLAIMS("abstention_with_claims"),
    CAPABILITY_INVALID("capability_invalid"),
    CLAIM_INVALID("claim_invalid"),
    CLAIM_LIMIT_EXCEEDED("claim_limit_exceeded"),
    CLAIM_TEXT_INVALID("claim_text_invalid"),
    CLAIM_UNBOUND("claim_unbound"),
    CLAIMS_INVALID("claims_invalid"),
    EVIDENCE_INVALID("evidence_invalid"),
    EVIDENCE_LIMIT_EXCEEDED("evidence_limit_exceeded"),
    FIELD_MISSING("field_missing"),
    FIELD_NULL("field_null"),
    FIELD_UNKNOWN("field_unknown"),
    NOTICE_INVALID("notice_invalid"),

    /**
     * The input is not one strict JSON object: invalid JSON or UTF-8, a
     * duplicate key, a non-integer number, or a document past the kit bounds.
     */
    RECORD_INVALID("record_invalid"),
    REFERENCE_FOREIGN_SOURCE("reference_foreign_source"),
    REFERENCE_KIND_MISMATCH("reference_kind_mismatch"),

    /** A source text does not match the artifact the evidence references. */
    REFERENCE_MISMATCH("reference_mismatch"),
    REFERENCE_OUT_OF_BOUNDS("reference_out_of_bounds"),
    REGULATORY_TIER_INVALID("regulatory_tier_invalid"),
    REVIEW_REQUIRED("review_required"),
    SCHEMA_VERSION_UNSUPPORTED("schema_version_unsupported"),
    SOURCE_INVALID("source_invalid"),
    SUPPORT_INVALID("support_invalid"),
    VERIFICATION_INVALID("verification_invalid"),
    WITHHELD_INVALID("withheld_invalid"),
}

/**
 * A grounded-generation envelope or builder input was refused. The message is
 * the fixed [GroundedGenerationError.code] and never carries input.
 */
class GroundedGenerationException(
    val error: GroundedGenerationError,
) : IllegalArgumentException(error.code), OpenMedCodedError {
    override val errorCode: OpenMedErrorCode get() = OpenMedErrorCode.INPUT_ERROR
}

/**
 * Value-free descriptor of the one artifact an envelope's claims may cite.
 *
 * A text source is described by the SHA-256 of its UTF-8 bytes and its length
 * in Unicode scalars; an image source by the SHA-256 of its encoded bytes, its
 * pixel size and media type. The content itself is never stored.
 */
class GroundingSource internal constructor(
    val kind: Kind,
    /** `sha256:<hex>` of the UTF-8 text or of the encoded image. */
    val digest: String,
    /** Text length in Unicode scalars; null for images. */
    val length: Long?,
    /** Image width in pixels; null for text. */
    val width: Int?,
    /** Image height in pixels; null for text. */
    val height: Int?,
    /** Encoded image media type; null for text. */
    val mediaType: String?,
) {
    /** Kind of source artifact; [wireName] is the JSON value. */
    enum class Kind(val wireName: String) {
        TEXT("text"),
        IMAGE("image"),
    }

    /** Opaque `src_<hex>` locator every evidence reference into this source carries. */
    val locator: String get() = "src_" + digest.removePrefix(SHA256_PREFIX)

    override fun equals(other: Any?): Boolean =
        other is GroundingSource && kind == other.kind && digest == other.digest && length == other.length &&
            width == other.width && height == other.height && mediaType == other.mediaType

    override fun hashCode(): Int = listOf(kind, digest, length, width, height, mediaType).hashCode()

    override fun toString(): String = when (kind) {
        Kind.TEXT -> "GroundingSource(kind=text, length=$length)"
        Kind.IMAGE -> "GroundingSource(kind=image, width=$width, height=$height)"
    }

    companion object {
        /** Image media types a source may declare. */
        @JvmField
        val IMAGE_MEDIA_TYPES: Set<String> = setOf("image/jpeg", "image/png", "image/webp")

        /** Largest image edge in pixels. */
        const val MAX_IMAGE_EDGE: Int = 65_536

        /**
         * Describes a text source by its digest and Unicode scalar length.
         *
         * @param text The exact source text the claims cite. It is hashed and
         *   measured, never stored.
         * @throws GroundedGenerationException `source_invalid` for text with an
         *   unpaired surrogate, which has no UTF-8 form.
         */
        @JvmStatic
        fun text(text: String): GroundingSource = GroundingSource(
            kind = Kind.TEXT,
            digest = sha256Text(text, GroundedGenerationError.SOURCE_INVALID),
            length = UnicodeOffsetContract.scalarLength(text).toLong(),
            width = null,
            height = null,
            mediaType = null,
        )

        /**
         * Describes an encoded image source.
         *
         * @param digest SHA-256 of the encoded bytes, bare lowercase hex or `sha256:<hex>`.
         * @param width Width in pixels, 1 to [MAX_IMAGE_EDGE].
         * @param height Height in pixels, 1 to [MAX_IMAGE_EDGE].
         * @param mediaType `image/png`, `image/jpeg` or `image/webp`.
         * @throws GroundedGenerationException `source_invalid`.
         */
        @JvmStatic
        fun image(digest: String, width: Int, height: Int, mediaType: String): GroundingSource {
            val prefixed = if (Grammar.isHex64(digest)) SHA256_PREFIX + digest else digest
            if (!Grammar.isSha256(prefixed) || width !in 1..MAX_IMAGE_EDGE || height !in 1..MAX_IMAGE_EDGE ||
                mediaType !in IMAGE_MEDIA_TYPES
            ) {
                reject(GroundedGenerationError.SOURCE_INVALID)
            }
            return GroundingSource(
                kind = Kind.IMAGE,
                digest = prefixed,
                length = null,
                width = width,
                height = height,
                mediaType = mediaType,
            )
        }
    }
}

/** A half-open pixel rectangle inside an image source. */
data class GroundedBox(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
    internal val isValid: Boolean
        get() = listOf(x0, y0, x1, y1).all { it in 0..GroundingSource.MAX_IMAGE_EDGE } && x0 < x1 && y0 < y1
}

/**
 * One evidence reference a claim cites, as a value-free `EvidenceRef`.
 *
 * A text reference ([Kind.TEXT_SPAN]) holds half-open Unicode scalar offsets
 * into the source and the SHA-256 of the covered text. An image reference
 * ([Kind.DIGEST]) holds the whole-image digest and a [box]. Both carry the
 * source's opaque [locator], never text, a path or a URL.
 */
class GroundedEvidence internal constructor(
    val kind: Kind,
    /** `text` for text spans, `image` for image regions. */
    val evidenceType: String,
    /** `sha256:` or keyed `hmac-sha256:` digest of the referenced content. */
    val digest: String,
    /** Opaque `src_<hex>` locator of the source artifact. */
    val locator: String,
    /** Optional media type of the referenced bytes. */
    val mediaType: String?,
    /** Optional controlled schema identifier of the referenced document. */
    val evidenceSchema: String?,
    /** Inclusive Unicode scalar start of a text span; null for images. */
    val start: Long?,
    /** Exclusive Unicode scalar end of a text span; null for images. */
    val end: Long?,
    /** Pixel rectangle of an image reference; null for text spans. */
    val box: GroundedBox?,
) {
    /** `EvidenceRef` kind; [wireName] is the JSON value. */
    enum class Kind(val wireName: String) {
        DIGEST("digest"),
        TEXT_SPAN("text_span"),
    }

    /**
     * The source text a text-span reference covers, sliced by Unicode scalars.
     *
     * @param source The exact source text the envelope was built from.
     * @throws GroundedGenerationException `reference_kind_mismatch` for an
     *   image reference, `reference_mismatch` when [source] is not the
     *   referenced artifact, `reference_out_of_bounds` when the span lies
     *   outside it.
     */
    fun coveredText(source: String): String {
        val (first, last) = resolvedSpan(source)
        return UnicodeOffsetContract.substring(source, first, last)
    }

    /**
     * The UTF-16 range of a text-span reference, for JVM and Android text APIs.
     *
     * Public offsets stay Unicode scalars; convert only at the platform
     * boundary. Throws the same codes as [coveredText].
     */
    fun utf16Span(source: String): Utf16Span {
        val (first, last) = resolvedSpan(source)
        return UnicodeOffsetContract.utf16Span(source, first, last)
    }

    private fun resolvedSpan(source: String): Pair<Int, Int> {
        val first = start
        val last = end
        if (kind != Kind.TEXT_SPAN || first == null || last == null) {
            reject(GroundedGenerationError.REFERENCE_KIND_MISMATCH)
        }
        val described = try {
            GroundingSource.text(source)
        } catch (_: GroundedGenerationException) {
            reject(GroundedGenerationError.REFERENCE_MISMATCH)
        }
        if (described.locator != locator) reject(GroundedGenerationError.REFERENCE_MISMATCH)
        val length = described.length ?: 0L
        if (first >= last || last > length) reject(GroundedGenerationError.REFERENCE_OUT_OF_BOUNDS)
        return first.toInt() to last.toInt()
    }

    internal fun check(source: GroundingSource) {
        if (locator != source.locator) reject(GroundedGenerationError.REFERENCE_FOREIGN_SOURCE)
        when (source.kind) {
            GroundingSource.Kind.TEXT -> {
                if (kind != Kind.TEXT_SPAN) reject(GroundedGenerationError.REFERENCE_KIND_MISMATCH)
                val last = end
                val length = source.length
                if (last == null || length == null || last > length) {
                    reject(GroundedGenerationError.REFERENCE_OUT_OF_BOUNDS)
                }
            }
            GroundingSource.Kind.IMAGE -> {
                if (kind != Kind.DIGEST) reject(GroundedGenerationError.REFERENCE_KIND_MISMATCH)
                if (digest != source.digest) reject(GroundedGenerationError.REFERENCE_FOREIGN_SOURCE)
                val region = box
                val width = source.width
                val height = source.height
                if (region == null || width == null || height == null || region.x1 > width || region.y1 > height) {
                    reject(GroundedGenerationError.REFERENCE_OUT_OF_BOUNDS)
                }
            }
        }
    }

    override fun equals(other: Any?): Boolean =
        other is GroundedEvidence && kind == other.kind && evidenceType == other.evidenceType &&
            digest == other.digest && locator == other.locator && mediaType == other.mediaType &&
            evidenceSchema == other.evidenceSchema && start == other.start && end == other.end && box == other.box

    override fun hashCode(): Int =
        listOf(kind, evidenceType, digest, locator, mediaType, evidenceSchema, start, end, box).hashCode()

    override fun toString(): String = when (kind) {
        Kind.TEXT_SPAN -> "GroundedEvidence(kind=text_span, start=$start, end=$end)"
        Kind.DIGEST -> "GroundedEvidence(kind=digest, box=${box?.let { "[${it.x0}, ${it.y0}, ${it.x1}, ${it.y1}]" }})"
    }

    companion object {
        /**
         * References `text[start until end]`, in Unicode scalars, without keeping the text.
         *
         * @param text The exact source text.
         * @param start Inclusive Unicode scalar offset.
         * @param end Exclusive Unicode scalar offset, greater than [start].
         * @param source The descriptor of [text] when the caller already built one.
         * @throws GroundedGenerationException `reference_out_of_bounds` for
         *   offsets outside [text], `reference_mismatch` when [source] does not
         *   describe a text of the same length, `source_invalid` when [text]
         *   has an unpaired surrogate.
         */
        @JvmStatic
        @JvmOverloads
        fun textSpan(text: String, start: Long, end: Long, source: GroundingSource? = null): GroundedEvidence {
            val length = UnicodeOffsetContract.scalarLength(text).toLong()
            val described = source ?: GroundingSource.text(text)
            if (described.kind != GroundingSource.Kind.TEXT || described.length != length) {
                reject(GroundedGenerationError.REFERENCE_MISMATCH)
            }
            if (start < 0 || end < 1 || start >= end || end > length) {
                reject(GroundedGenerationError.REFERENCE_OUT_OF_BOUNDS)
            }
            val covered = UnicodeOffsetContract.substring(text, start.toInt(), end.toInt())
            return GroundedEvidence(
                kind = Kind.TEXT_SPAN,
                evidenceType = TEXT_EVIDENCE_TYPE,
                digest = sha256Text(covered, GroundedGenerationError.EVIDENCE_INVALID),
                locator = described.locator,
                mediaType = null,
                evidenceSchema = null,
                start = start,
                end = end,
                box = null,
            )
        }

        /**
         * References a pixel rectangle of an image source.
         *
         * @throws GroundedGenerationException `reference_kind_mismatch` for a
         *   text source, `evidence_invalid` for an empty or inverted box,
         *   `reference_out_of_bounds` for a box outside the image.
         */
        @JvmStatic
        fun imageRegion(source: GroundingSource, box: GroundedBox): GroundedEvidence {
            if (source.kind != GroundingSource.Kind.IMAGE) reject(GroundedGenerationError.REFERENCE_KIND_MISMATCH)
            if (!box.isValid) reject(GroundedGenerationError.EVIDENCE_INVALID)
            val evidence = GroundedEvidence(
                kind = Kind.DIGEST,
                evidenceType = IMAGE_EVIDENCE_TYPE,
                digest = source.digest,
                locator = source.locator,
                mediaType = source.mediaType,
                evidenceSchema = null,
                start = null,
                end = null,
                box = box,
            )
            evidence.check(source)
            return evidence
        }
    }
}

/**
 * One generated claim bound to evidence in the envelope's source.
 *
 * [text] is protected in-memory output: it is never encoded and [toString]
 * omits it. A claim parsed from the value-free JSON form has `text == null`.
 */
class GroundedClaim internal constructor(
    /** Protected claim text; null for a claim parsed from JSON. Never log it. */
    val text: String?,
    /** `sha256:<hex>` of the UTF-8 claim text. */
    val claimDigest: String,
    evidence: List<GroundedEvidence>,
    val support: Support,
    /** Optional controlled token naming the schema field or class the claim fills. */
    val claimClass: String?,
) {
    /** One or more distinct evidence references, in first-seen order. */
    val evidence: List<GroundedEvidence> = evidence.distinct()

    init {
        if (this.evidence.isEmpty()) reject(GroundedGenerationError.CLAIM_UNBOUND)
        if (this.evidence.size > GroundedGeneration.MAX_EVIDENCE_PER_CLAIM) {
            reject(GroundedGenerationError.EVIDENCE_LIMIT_EXCEEDED)
        }
        if (claimClass != null && !Grammar.isToken(claimClass)) reject(GroundedGenerationError.CLAIM_INVALID)
    }

    /**
     * Creates a claim from generated text, computing its digest.
     *
     * @param text Protected claim text: not blank, at most [MAX_TEXT_SCALARS] scalars.
     * @param evidence One or more references; duplicates are dropped in order.
     * @param support The claim's support state.
     * @param claimClass Optional controlled token such as `medication`.
     * @throws GroundedGenerationException `claim_text_invalid`, `claim_unbound`,
     *   `evidence_limit_exceeded` or `claim_invalid`.
     */
    @JvmOverloads
    constructor(
        text: String,
        evidence: List<GroundedEvidence>,
        support: Support = Support.UNVERIFIED,
        claimClass: String? = null,
    ) : this(
        text = text,
        claimDigest = claimTextDigest(text),
        evidence = evidence,
        support = support,
        claimClass = claimClass,
    )

    /** Support state of a claim; [wireName] is the JSON value. */
    enum class Support(val wireName: String) {
        /** No entailment check ran. */
        UNVERIFIED("unverified"),
        SUPPORTED("supported"),
        CONTRADICTED("contradicted"),
        UNRESOLVED("unresolved"),
    }

    override fun equals(other: Any?): Boolean =
        other is GroundedClaim && text == other.text && claimDigest == other.claimDigest &&
            evidence == other.evidence && support == other.support && claimClass == other.claimClass

    override fun hashCode(): Int = listOf(text, claimDigest, evidence, support, claimClass).hashCode()

    override fun toString(): String = "GroundedClaim(evidence=${evidence.size}, support=${support.wireName})"

    companion object {
        /** Largest claim text, in Unicode scalars. */
        const val MAX_TEXT_SCALARS: Int = 65_536

        private fun claimTextDigest(text: String): String {
            if (text.all { Grammar.isPythonWhitespace(it.code) } ||
                UnicodeOffsetContract.scalarLength(text) > MAX_TEXT_SCALARS
            ) {
                reject(GroundedGenerationError.CLAIM_TEXT_INVALID)
            }
            return sha256Text(text, GroundedGenerationError.CLAIM_TEXT_INVALID)
        }
    }
}

/**
 * The shared abstention record an envelope carries when it releases no claim.
 *
 * It mirrors Python `openmed.multimodal.abstention.AbstentionRecord` read at
 * schema version 3, including the generative reasons: [stage] and [reason]
 * are controlled codes, and [schemaVersion] is the reason's schema version.
 *
 * @throws GroundedGenerationException `abstention_invalid` for an unknown
 *   stage or reason, or a reason the stage does not allow.
 */
data class GroundedAbstention(val stage: String, val reason: String) {
    /** Schema version the record serializes with: 1, 2 or 3. */
    val schemaVersion: Int = REASON_VERSIONS[reason] ?: reject(GroundedGenerationError.ABSTENTION_INVALID)

    init {
        if (reason !in ALLOWED_REASONS[stage].orEmpty()) reject(GroundedGenerationError.ABSTENTION_INVALID)
    }

    companion object {
        /** Latest abstention schema version this reader accepts. */
        const val LATEST_SCHEMA_VERSION: Int = 3

        private val V1 = setOf(
            "unsupported_media", "malformed_media", "resource_limit", "low_quality", "phi_uncertainty",
            "speaker_uncertainty", "temporal_instability", "provider_unavailable",
        )
        private val V2 = setOf(
            "consent_unavailable", "consent_withdrawn", "capture_interrupted", "language_unsupported",
            "language_uncertain", "policy_refused",
        )
        private val V3 = setOf(
            "insufficient_evidence", "unsupported_claim", "schema_incomplete", "schema_violation",
            "context_exceeded", "provider_unqualified",
        )
        private val REASON_VERSIONS: Map<String, Int> =
            V1.associateWith { 1 } + V2.associateWith { 2 } + V3.associateWith { 3 }
        private val SHARED_LATE = setOf(
            "resource_limit", "low_quality", "phi_uncertainty", "speaker_uncertainty", "temporal_instability",
            "consent_withdrawn", "capture_interrupted", "language_unsupported", "language_uncertain",
            "policy_refused",
        ) + V3
        private val ALLOWED_REASONS: Map<String, Set<String>> = mapOf(
            "preflight" to setOf(
                "unsupported_media", "resource_limit", "provider_unavailable", "consent_unavailable",
                "consent_withdrawn", "language_unsupported", "policy_refused",
            ),
            "decode" to setOf("malformed_media", "resource_limit", "low_quality", "consent_withdrawn", "capture_interrupted"),
            "inference" to SHARED_LATE + "provider_unavailable",
            "post_process" to SHARED_LATE,
        )
    }
}

/**
 * Released generated claims bound to source evidence, or an abstention.
 *
 * The Kotlin form of Python `openmed.clinical.grounded_generation.GroundedGeneration`
 * and Swift `OpenMedGroundedGeneration`. Every released claim cites at least
 * one in-bounds reference into the one [source] and none into another
 * artifact; released claims carry the support state of [verification]; an
 * envelope releases claims or abstains, never both and never neither;
 * [regulatoryTier] is required and [notice] is the published notice for that
 * tier; [reviewRequired] is always true.
 *
 * [fromJson] parses the value-free JSON form with the same checks, in the
 * same order and with the same reason codes as Python's `from_json`, and
 * [toJson] re-encodes it byte for byte as Python's `to_json()` (RFC 8785).
 * The JSON carries offsets, digests, counts and controlled codes only, never
 * claim or source text. Nothing here calls a model or the network, and an
 * envelope never triggers a clinical action: it always requires review.
 *
 * @param capability Controlled capability code, for example `brief` or `visual_qa`.
 * @param regulatoryTier `non_clinical`, `informational`, `assistive_review` or `restricted`.
 * @param source The one artifact claims may cite.
 * @param claims Released claims, at most [MAX_CLAIMS].
 * @param withheld Withheld-claim counts by reason; missing reasons are zero.
 * @param abstention Required when [claims] is empty, refused otherwise.
 * @param verification How released claims were checked.
 * @param notice A published notice for the tier; the tier's notice when null.
 * @throws GroundedGenerationException with the code Python raises.
 */
class GroundedGeneration @JvmOverloads constructor(
    capability: String,
    regulatoryTier: String,
    source: GroundingSource,
    claims: List<GroundedClaim>,
    withheld: Map<WithheldReason, Long> = emptyMap(),
    abstention: GroundedAbstention? = null,
    verification: Verification = Verification.NONE,
    notice: OpenMedDisclaimer? = null,
) {
    /** How released claims were checked; [wireName] is the JSON value. */
    enum class Verification(val wireName: String, internal val releasedSupport: GroundedClaim.Support) {
        /** No entailment check ran; released claims are `unverified`. */
        NONE("none", GroundedClaim.Support.UNVERIFIED),

        /** A caller-supplied local NLI check ran; released claims are `supported`. */
        LOCAL_NLI("local_nli", GroundedClaim.Support.SUPPORTED),
    }

    /** Fixed reasons a generated claim is withheld, in serialized order. */
    enum class WithheldReason(val wireName: String) {
        CONTRADICTED("contradicted"),
        FOREIGN_SOURCE("foreign_source"),
        QUOTE_AMBIGUOUS("quote_ambiguous"),
        QUOTE_NOT_FOUND("quote_not_found"),
        UNCITED("uncited"),
        UNRESOLVED("unresolved"),
    }

    /** Controlled capability code. */
    val capability: String = capability
    val regulatoryTier: String = regulatoryTier
    val source: GroundingSource = source
    val claims: List<GroundedClaim> = claims.toList()

    /** Withheld-claim counts for every reason, zero-filled. */
    val withheld: Map<WithheldReason, Long>

    /** Shared abstention record; present exactly when no claim is released. */
    val abstention: GroundedAbstention? = abstention
    val verification: Verification = verification

    /** Published notice for [regulatoryTier]. */
    val notice: OpenMedDisclaimer

    init {
        if (!Grammar.isCapability(capability)) reject(GroundedGenerationError.CAPABILITY_INVALID)
        if (regulatoryTier !in REGULATORY_TIERS) reject(GroundedGenerationError.REGULATORY_TIER_INVALID)
        this.notice = resolveNotice(notice, regulatoryTier)
        if (this.claims.size > MAX_CLAIMS) reject(GroundedGenerationError.CLAIM_LIMIT_EXCEEDED)
        checkClaims(this.claims, source, verification)
        this.withheld = WithheldReason.entries.associateWith { reason ->
            val count = withheld[reason] ?: 0L
            if (count !in 0L..MAX_SAFE_INTEGER) reject(GroundedGenerationError.WITHHELD_INVALID)
            count
        }
        checkAbstention(abstention, released = this.claims.isNotEmpty())
    }

    /** Always true: generated output never bypasses human review. */
    val reviewRequired: Boolean get() = true

    /** Whether at least one claim is released. */
    val released: Boolean get() = claims.isNotEmpty()

    /** Total withheld claims across every reason. */
    val withheldTotal: Long get() = withheld.values.sum()

    /** RFC 8785 canonical JSON, byte-identical to Python's `to_json()`. */
    fun toJson(): String = StringBuilder().also { node().canonical(it) }.toString()

    /** `sha256:<hex>` of [toJson], equal to Python's `envelope_digest`. */
    val envelopeDigest: String get() = sha256Bytes(toJson().toByteArray(Charsets.UTF_8))

    override fun equals(other: Any?): Boolean =
        other is GroundedGeneration && capability == other.capability && regulatoryTier == other.regulatoryTier &&
            source == other.source && claims == other.claims && withheld == other.withheld &&
            abstention == other.abstention && verification == other.verification && notice.id == other.notice.id

    override fun hashCode(): Int =
        listOf(capability, regulatoryTier, source, claims, withheld, abstention, verification, notice.id).hashCode()

    override fun toString(): String =
        "GroundedGeneration(claims=${claims.size}, withheld=$withheldTotal, abstained=${abstention != null}, " +
            "reviewRequired=true)"

    companion object {
        /** Envelope schema version. */
        const val SCHEMA_VERSION: Int = 1

        /** Most claims one envelope releases. */
        const val MAX_CLAIMS: Int = 256

        /** Most distinct evidence references one claim cites. */
        const val MAX_EVIDENCE_PER_CLAIM: Int = 64

        /** Largest JSON document [fromJson] reads, in bytes (or UTF-16 units for a String). */
        const val MAX_DOCUMENT_BYTES: Int = 16 * 1_048_576

        /** Deepest JSON nesting [fromJson] reads. */
        const val MAX_NESTING_DEPTH: Int = 64

        /** Largest integer the envelope accepts, 2^53 - 1. */
        const val MAX_SAFE_INTEGER: Long = 9_007_199_254_740_991L

        /** Regulatory tiers an envelope may declare. */
        @JvmField
        val REGULATORY_TIERS: Set<String> = setOf("non_clinical", "informational", "assistive_review", "restricted")

        /**
         * Parses the strict value-free JSON form; parsed claims carry `text == null`.
         *
         * Duplicate keys, unknown or missing members, `null` members,
         * non-integer numbers, documents past the kit bounds and offsets past
         * the declared source length are refused with a fixed code.
         *
         * @throws GroundedGenerationException; the exception never carries input.
         */
        @JvmStatic
        fun fromJson(json: String): GroundedGeneration {
            if (json.length > MAX_DOCUMENT_BYTES) reject(GroundedGenerationError.RECORD_INVALID)
            return parseEnvelope(JsonReader(json, MAX_NESTING_DEPTH).document())
        }

        /** Parses UTF-8 JSON bytes; malformed UTF-8 is `record_invalid`. See [fromJson]. */
        @JvmStatic
        fun fromJson(json: ByteArray): GroundedGeneration {
            if (json.size > MAX_DOCUMENT_BYTES) reject(GroundedGenerationError.RECORD_INVALID)
            val text = try {
                Charsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(json))
                    .toString()
            } catch (_: CharacterCodingException) {
                reject(GroundedGenerationError.RECORD_INVALID)
            }
            return fromJson(text)
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing, in Python's check order.

private const val SHA256_PREFIX = "sha256:"
private const val TEXT_EVIDENCE_TYPE = "text"
private const val IMAGE_EVIDENCE_TYPE = "image"

private fun reject(error: GroundedGenerationError): Nothing = throw GroundedGenerationException(error)

private fun parseEnvelope(root: Node): GroundedGeneration {
    val payload = (root as? Node.Obj)?.members ?: reject(GroundedGenerationError.RECORD_INVALID)
    requireKeys(
        payload,
        required = setOf(
            "capability", "claims", "notice", "regulatory_tier", "review_required", "schema_version", "source",
            "verification", "withheld",
        ),
        optional = setOf("abstention"),
    )
    val rawClaims = (payload["claims"] as? Node.Arr)?.items ?: reject(GroundedGenerationError.CLAIMS_INVALID)
    if (rawClaims.size > GroundedGeneration.MAX_CLAIMS) reject(GroundedGenerationError.CLAIM_LIMIT_EXCEEDED)
    val rawWithheld = (payload["withheld"] as? Node.Obj)?.members
    if (rawWithheld == null || rawWithheld.keys != GroundedGeneration.WithheldReason.entries.map { it.wireName }.toSet()) {
        reject(GroundedGenerationError.WITHHELD_INVALID)
    }
    val abstention = payload["abstention"]?.let(::parseAbstention)
    val tier = (payload["regulatory_tier"] as? Node.Str)?.value ?: reject(GroundedGenerationError.REGULATORY_TIER_INVALID)
    if (tier !in GroundedGeneration.REGULATORY_TIERS) reject(GroundedGenerationError.REGULATORY_TIER_INVALID)
    val source = parseSource(payload.getValue("source"))
    val claims = rawClaims.map(::parseClaim)
    val notice = parseNotice(payload.getValue("notice"))
    // Python's constructor checks follow, in its order.
    if (payload["schema_version"]?.long(1L..1L) == null) reject(GroundedGenerationError.SCHEMA_VERSION_UNSUPPORTED)
    val capability = (payload["capability"] as? Node.Str)?.value
    if (capability == null || !Grammar.isCapability(capability)) reject(GroundedGenerationError.CAPABILITY_INVALID)
    resolveNotice(notice, tier)
    if (payload["review_required"] != Node.Bool(true)) reject(GroundedGenerationError.REVIEW_REQUIRED)
    val rawVerification = (payload["verification"] as? Node.Str)?.value
    val verification = GroundedGeneration.Verification.entries.firstOrNull { it.wireName == rawVerification }
        ?: reject(GroundedGenerationError.VERIFICATION_INVALID)
    checkClaims(claims, source, verification)
    val withheld = GroundedGeneration.WithheldReason.entries.associateWith { reason ->
        rawWithheld.getValue(reason.wireName).long(0L..GroundedGeneration.MAX_SAFE_INTEGER)
            ?: reject(GroundedGenerationError.WITHHELD_INVALID)
    }
    checkAbstention(abstention, released = claims.isNotEmpty())
    return GroundedGeneration(
        capability = capability,
        regulatoryTier = tier,
        source = source,
        claims = claims,
        withheld = withheld,
        abstention = abstention,
        verification = verification,
        notice = notice,
    )
}

private fun checkClaims(
    claims: List<GroundedClaim>,
    source: GroundingSource,
    verification: GroundedGeneration.Verification,
) {
    for (claim in claims) {
        if (claim.support != verification.releasedSupport) reject(GroundedGenerationError.SUPPORT_INVALID)
        for (evidence in claim.evidence) evidence.check(source)
    }
}

private fun checkAbstention(abstention: GroundedAbstention?, released: Boolean) {
    if (abstention != null && released) reject(GroundedGenerationError.ABSTENTION_WITH_CLAIMS)
    if (abstention == null && !released) reject(GroundedGenerationError.ABSTENTION_REQUIRED)
}

private fun resolveNotice(notice: OpenMedDisclaimer?, tier: String): OpenMedDisclaimer {
    if (notice == null) return OpenMedDisclaimer.forTier(tier)
    val published = OpenMedDisclaimer.byId(notice.id)
    if (published == null || published.versionDigest != notice.versionDigest || published.tier != notice.tier ||
        notice.tier != tier
    ) {
        reject(GroundedGenerationError.NOTICE_INVALID)
    }
    return published
}

private fun parseNotice(value: Node): OpenMedDisclaimer {
    val payload = (value as? Node.Obj)?.members ?: reject(GroundedGenerationError.NOTICE_INVALID)
    requireKeys(payload, required = setOf("notice_id", "version_digest"))
    val id = (payload["notice_id"] as? Node.Str)?.value
    val notice = id?.let(OpenMedDisclaimer::byId)
    if (notice == null || payload["version_digest"] != Node.Str(notice.versionDigest)) {
        reject(GroundedGenerationError.NOTICE_INVALID)
    }
    return notice
}

/** Python `AbstentionRecord.from_dict` at the latest reader version. */
private fun parseAbstention(value: Node): GroundedAbstention {
    val fields = (value as? Node.Obj)?.members
    val version = fields?.get("schema_version")?.long(Long.MIN_VALUE..GroundedAbstention.LATEST_SCHEMA_VERSION.toLong())
    val stage = (fields?.get("stage") as? Node.Str)?.value
    val reason = (fields?.get("reason") as? Node.Str)?.value
    if (fields == null || fields.keys != setOf("reason", "schema_version", "stage") || version == null ||
        stage == null || reason == null
    ) {
        reject(GroundedGenerationError.ABSTENTION_INVALID)
    }
    val record = GroundedAbstention(stage = stage, reason = reason)
    if (record.schemaVersion.toLong() != version) reject(GroundedGenerationError.ABSTENTION_INVALID)
    return record
}

private fun parseSource(value: Node): GroundingSource {
    val payload = (value as? Node.Obj)?.members ?: reject(GroundedGenerationError.SOURCE_INVALID)
    val isText = payload["kind"] == Node.Str(GroundingSource.Kind.TEXT.wireName)
    requireKeys(
        payload,
        required = if (isText) setOf("digest", "kind", "length") else setOf("digest", "height", "kind", "media_type", "width"),
    )
    val rawKind = (payload["kind"] as? Node.Str)?.value
    val kind = GroundingSource.Kind.entries.firstOrNull { it.wireName == rawKind }
    val digest = (payload["digest"] as? Node.Str)?.value
    if (kind == null || digest == null || !Grammar.isSha256(digest)) reject(GroundedGenerationError.SOURCE_INVALID)
    if (kind == GroundingSource.Kind.TEXT) {
        val length = payload.getValue("length").long(0L..GroundedGeneration.MAX_SAFE_INTEGER)
            ?: reject(GroundedGenerationError.SOURCE_INVALID)
        return GroundingSource(
            kind = kind,
            digest = digest,
            length = length,
            width = null,
            height = null,
            mediaType = null,
        )
    }
    val edges = 1L..GroundingSource.MAX_IMAGE_EDGE.toLong()
    val width = payload.getValue("width").long(edges)
    val height = payload.getValue("height").long(edges)
    val mediaType = (payload["media_type"] as? Node.Str)?.value
    if (width == null || height == null || mediaType !in GroundingSource.IMAGE_MEDIA_TYPES) {
        reject(GroundedGenerationError.SOURCE_INVALID)
    }
    return GroundingSource(
        kind = kind,
        digest = digest,
        length = null,
        width = width.toInt(),
        height = height.toInt(),
        mediaType = mediaType,
    )
}

/** Python `GroundedClaim.from_dict` followed by its constructor checks, in order. */
private fun parseClaim(value: Node): GroundedClaim {
    val payload = (value as? Node.Obj)?.members ?: reject(GroundedGenerationError.CLAIM_INVALID)
    requireKeys(payload, required = setOf("claim_digest", "evidence", "support"), optional = setOf("claim_class"))
    val rawEvidence = (payload["evidence"] as? Node.Arr)?.items ?: reject(GroundedGenerationError.EVIDENCE_INVALID)
    val evidence = rawEvidence.map(::parseEvidence)
    val digest = (payload["claim_digest"] as? Node.Str)?.value
    if (digest == null || !Grammar.isSha256(digest)) reject(GroundedGenerationError.CLAIM_INVALID)
    val unique = evidence.distinct()
    if (unique.isEmpty()) reject(GroundedGenerationError.CLAIM_UNBOUND)
    if (unique.size > GroundedGeneration.MAX_EVIDENCE_PER_CLAIM) reject(GroundedGenerationError.EVIDENCE_LIMIT_EXCEEDED)
    val rawSupport = (payload["support"] as? Node.Str)?.value
    val support = GroundedClaim.Support.entries.firstOrNull { it.wireName == rawSupport }
        ?: reject(GroundedGenerationError.SUPPORT_INVALID)
    val claimClass = payload["claim_class"]?.let { raw ->
        (raw as? Node.Str)?.value?.takeIf(Grammar::isToken) ?: reject(GroundedGenerationError.CLAIM_INVALID)
    }
    return GroundedClaim(
        text = null,
        claimDigest = digest,
        evidence = unique,
        support = support,
        claimClass = claimClass,
    )
}

/**
 * Python `GroundedEvidence.from_dict`: `EvidenceRef` failures collapse to
 * `evidence_invalid`, exactly as Python maps `EvidenceRefError`.
 */
private fun parseEvidence(value: Node): GroundedEvidence {
    val payload = (value as? Node.Obj)?.members ?: reject(GroundedGenerationError.EVIDENCE_INVALID)
    requireKeys(payload, required = setOf("ref"), optional = setOf("box"))
    val ref = parseReference(payload.getValue("ref")) ?: reject(GroundedGenerationError.EVIDENCE_INVALID)
    val box = payload["box"]?.let { raw ->
        val items = (raw as? Node.Arr)?.items ?: reject(GroundedGenerationError.EVIDENCE_INVALID)
        val edges = 0L..GroundingSource.MAX_IMAGE_EDGE.toLong()
        val values = items.mapNotNull { it.long(edges)?.toInt() }
        if (items.size != 4 || values.size != 4) reject(GroundedGenerationError.EVIDENCE_INVALID)
        GroundedBox(x0 = values[0], y0 = values[1], x1 = values[2], y1 = values[3])
    }
    val locator = ref.locator ?: reject(GroundedGenerationError.EVIDENCE_INVALID)
    val valid = when (ref.kind) {
        GroundedEvidence.Kind.TEXT_SPAN -> ref.evidenceType == TEXT_EVIDENCE_TYPE && box == null
        GroundedEvidence.Kind.DIGEST -> ref.evidenceType == IMAGE_EVIDENCE_TYPE && box != null && box.isValid
    }
    if (!valid) reject(GroundedGenerationError.EVIDENCE_INVALID)
    return GroundedEvidence(
        kind = ref.kind,
        evidenceType = ref.evidenceType,
        digest = ref.digest,
        locator = locator,
        mediaType = ref.mediaType,
        evidenceSchema = ref.evidenceSchema,
        start = ref.start,
        end = ref.end,
        box = box,
    )
}

private class Reference(
    val kind: GroundedEvidence.Kind,
    val evidenceType: String,
    val digest: String,
    val locator: String?,
    val mediaType: String?,
    val evidenceSchema: String?,
    val start: Long?,
    val end: Long?,
)

private val REFERENCE_REQUIRED = setOf("digest", "evidence_type", "kind", "schema_version")
private val REFERENCE_OPTIONAL = setOf("evidence_schema", "location", "locator", "media_type")

/** Python `EvidenceRef.from_dict` and its constructor checks; null when any fails. */
private fun parseReference(value: Node): Reference? {
    val payload = (value as? Node.Obj)?.members ?: return null
    if (!(REFERENCE_REQUIRED + REFERENCE_OPTIONAL).containsAll(payload.keys) || !payload.keys.containsAll(REFERENCE_REQUIRED) ||
        REFERENCE_OPTIONAL.any { payload[it] == Node.Null }
    ) {
        return null
    }
    val optional = mutableMapOf<String, String?>()
    for ((key, valid) in listOf<Pair<String, (String) -> Boolean>>(
        "media_type" to Grammar::isMediaType,
        "evidence_schema" to Grammar::isSchemaId,
        "locator" to Grammar::isLocator,
    )) {
        val raw = payload[key] ?: continue
        optional[key] = (raw as? Node.Str)?.value?.takeIf(valid) ?: return null
    }
    if (payload["schema_version"]?.long(1L..1L) == null) return null
    val rawKind = (payload["kind"] as? Node.Str)?.value
    val kind = GroundedEvidence.Kind.entries.firstOrNull { it.wireName == rawKind } ?: return null
    val evidenceType = (payload["evidence_type"] as? Node.Str)?.value?.takeIf(Grammar::isToken) ?: return null
    val digest = (payload["digest"] as? Node.Str)?.value?.takeIf(Grammar::isEvidenceDigest) ?: return null
    var start: Long? = null
    var end: Long? = null
    when (kind) {
        GroundedEvidence.Kind.DIGEST -> if (payload.containsKey("location")) return null
        GroundedEvidence.Kind.TEXT_SPAN -> {
            val location = (payload["location"] as? Node.Obj)?.members ?: return null
            if (location.keys != setOf("end", "start")) return null
            val first = location.getValue("start").long(0L..GroundedGeneration.MAX_SAFE_INTEGER) ?: return null
            val last = location.getValue("end").long(0L..GroundedGeneration.MAX_SAFE_INTEGER) ?: return null
            if (first >= last) return null
            start = first
            end = last
        }
    }
    return Reference(
        kind = kind,
        evidenceType = evidenceType,
        digest = digest,
        locator = optional["locator"],
        mediaType = optional["media_type"],
        evidenceSchema = optional["evidence_schema"],
        start = start,
        end = end,
    )
}

/** Python `_require_keys`: unknown, then missing, then `null` members. */
private fun requireKeys(payload: Map<String, Node>, required: Set<String>, optional: Set<String> = emptySet()) {
    val known = required + optional
    if (!known.containsAll(payload.keys)) reject(GroundedGenerationError.FIELD_UNKNOWN)
    if (!payload.keys.containsAll(required)) reject(GroundedGenerationError.FIELD_MISSING)
    if (known.any { payload[it] == Node.Null }) reject(GroundedGenerationError.FIELD_NULL)
}

// ---------------------------------------------------------------------------
// Encoding.

private fun GroundingSource.node(): Node = when (kind) {
    GroundingSource.Kind.TEXT -> Node.Obj(
        mapOf("digest" to Node.Str(digest), "kind" to Node.Str(kind.wireName), "length" to Node.Num(length ?: 0L)),
    )
    GroundingSource.Kind.IMAGE -> Node.Obj(
        mapOf(
            "digest" to Node.Str(digest),
            "height" to Node.Num((height ?: 0).toLong()),
            "kind" to Node.Str(kind.wireName),
            "media_type" to Node.Str(mediaType.orEmpty()),
            "width" to Node.Num((width ?: 0).toLong()),
        ),
    )
}

private fun GroundedEvidence.node(): Node {
    val ref = linkedMapOf<String, Node>(
        "digest" to Node.Str(digest),
        "evidence_type" to Node.Str(evidenceType),
        "kind" to Node.Str(kind.wireName),
        "locator" to Node.Str(locator),
        "schema_version" to Node.Num(1L),
    )
    evidenceSchema?.let { ref["evidence_schema"] = Node.Str(it) }
    mediaType?.let { ref["media_type"] = Node.Str(it) }
    val first = start
    val last = end
    if (first != null && last != null) {
        ref["location"] = Node.Obj(mapOf("end" to Node.Num(last), "start" to Node.Num(first)))
    }
    val payload = linkedMapOf<String, Node>("ref" to Node.Obj(ref))
    box?.let { payload["box"] = Node.Arr(listOf(it.x0, it.y0, it.x1, it.y1).map { edge -> Node.Num(edge.toLong()) }) }
    return Node.Obj(payload)
}

private fun GroundedClaim.node(): Node {
    val payload = linkedMapOf(
        "claim_digest" to Node.Str(claimDigest),
        "evidence" to Node.Arr(evidence.map { it.node() }),
        "support" to Node.Str(support.wireName),
    )
    claimClass?.let { payload["claim_class"] = Node.Str(it) }
    return Node.Obj(payload)
}

private fun GroundedGeneration.node(): Node {
    val payload = linkedMapOf(
        "capability" to Node.Str(capability),
        "claims" to Node.Arr(claims.map { it.node() }),
        "notice" to Node.Obj(mapOf("notice_id" to Node.Str(notice.id), "version_digest" to Node.Str(notice.versionDigest))),
        "regulatory_tier" to Node.Str(regulatoryTier),
        "review_required" to Node.Bool(true),
        "schema_version" to Node.Num(GroundedGeneration.SCHEMA_VERSION.toLong()),
        "source" to source.node(),
        "verification" to Node.Str(verification.wireName),
        "withheld" to Node.Obj(withheld.entries.associate { it.key.wireName to Node.Num(it.value) }),
    )
    abstention?.let {
        payload["abstention"] = Node.Obj(
            mapOf(
                "reason" to Node.Str(it.reason),
                "schema_version" to Node.Num(it.schemaVersion.toLong()),
                "stage" to Node.Str(it.stage),
            ),
        )
    }
    return Node.Obj(payload)
}

private fun sha256Bytes(bytes: ByteArray): String =
    SHA256_PREFIX + MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

/** SHA-256 of the UTF-8 text; text with an unpaired surrogate has no UTF-8 form. */
private fun sha256Text(text: String, error: GroundedGenerationError): String {
    val bytes = try {
        Charsets.UTF_8.newEncoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .encode(java.nio.CharBuffer.wrap(text))
    } catch (_: CharacterCodingException) {
        reject(error)
    }
    return sha256Bytes(ByteArray(bytes.remaining()).also { bytes.get(it) })
}

// ---------------------------------------------------------------------------
// Grammars shared with the Python envelope.

private object Grammar {
    private fun lower(c: Char) = c in 'a'..'z'
    private fun digit(c: Char) = c in '0'..'9'
    private fun hex(c: Char) = digit(c) || c in 'a'..'f'

    fun isHex64(text: String): Boolean = text.length == 64 && text.all(::hex)

    fun isSha256(text: String): Boolean = text.startsWith(SHA256_PREFIX) && isHex64(text.substring(SHA256_PREFIX.length))

    /** `(?:sha256|hmac-sha256):[0-9a-f]{64}` */
    fun isEvidenceDigest(text: String): Boolean =
        isSha256(text) || (text.startsWith("hmac-sha256:") && isHex64(text.substring("hmac-sha256:".length)))

    /** `[a-z][a-z0-9_]{0,63}` */
    fun isToken(text: String): Boolean =
        text.length in 1..64 && lower(text[0]) && text.all { lower(it) || digit(it) || it == '_' }

    /** `[a-z][a-z0-9_]{0,63}(?:\.[a-z][a-z0-9_]{0,63})?` */
    fun isCapability(text: String): Boolean {
        val parts = text.split('.')
        return parts.size in 1..2 && parts.all(::isToken)
    }

    /** `[a-z][a-z0-9_.-]{0,127}` */
    fun isSchemaId(text: String): Boolean =
        text.length in 1..128 && lower(text[0]) && text.all { lower(it) || digit(it) || it in "_.-" }

    /** `(?=.{3,127}\Z)[a-z0-9][a-z0-9!#$&^_.+-]*\/[a-z0-9][a-z0-9!#$&^_.+-]*` */
    fun isMediaType(text: String): Boolean {
        val parts = text.split('/')
        if (text.length !in 3..127 || parts.size != 2) return false
        return parts.all { part ->
            part.isNotEmpty() && (lower(part[0]) || digit(part[0])) &&
                part.all { lower(it) || digit(it) || it in "!#$&^_.+-" }
        }
    }

    /** `[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}` */
    fun isLocator(text: String): Boolean {
        if (text.isEmpty() || !lower(text[0])) return false
        for (split in 1 until minOf(text.length, 33)) {
            if (text[split] != '_') continue
            val head = text.substring(1, split)
            val rest = text.substring(split + 1)
            if (head.all { lower(it) || digit(it) || it == '_' } && rest.length in 16..128 &&
                rest.all { lower(it) || digit(it) || it in 'A'..'Z' || it == '_' || it == '-' }
            ) {
                return true
            }
        }
        return false
    }

    /** Python `str.isspace()` code points, so blank claim text matches `str.strip()`. */
    private val pythonWhitespace = setOf(
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0, 0x1680, 0x2000, 0x2001, 0x2002,
        0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
    )

    fun isPythonWhitespace(codePoint: Int): Boolean = codePoint in pythonWhitespace
}

// ---------------------------------------------------------------------------
// Strict JSON with Python `json` semantics.

/** JSON value; integers of any size stay integers, and fractions never parse. */
private sealed class Node {
    data class Obj(val members: Map<String, Node>) : Node()

    data class Arr(val items: List<Node>) : Node()

    data class Str(val value: String) : Node()

    data class Num(val value: Long) : Node()

    /** An integer outside Long; it fails every range check, as in Python. */
    data object BigInt : Node()

    data class Bool(val value: Boolean) : Node()

    data object Null : Node()

    fun long(range: LongRange): Long? = (this as? Num)?.value?.takeIf { it in range }

    /** RFC 8785: members sorted by UTF-16 code units, no insignificant whitespace. */
    fun canonical(out: StringBuilder) {
        when (this) {
            is Obj -> {
                out.append('{')
                members.keys.sorted().forEachIndexed { index, key ->
                    if (index > 0) out.append(',')
                    quote(key, out)
                    out.append(':')
                    members.getValue(key).canonical(out)
                }
                out.append('}')
            }
            is Arr -> {
                out.append('[')
                items.forEachIndexed { index, item ->
                    if (index > 0) out.append(',')
                    item.canonical(out)
                }
                out.append(']')
            }
            is Str -> quote(value, out)
            is Num -> out.append(value)
            BigInt -> out.append('0')
            is Bool -> out.append(if (value) "true" else "false")
            Null -> out.append("null")
        }
    }

    private fun quote(value: String, out: StringBuilder) {
        out.append('"')
        for (c in value) {
            when (c) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\b' -> out.append("\\b")
                '\t' -> out.append("\\t")
                '\n' -> out.append("\\n")
                '\u000C' -> out.append("\\f")
                '\r' -> out.append("\\r")
                else -> if (c < ' ') out.append("\\u%04x".format(c.code)) else out.append(c)
            }
        }
        out.append('"')
    }
}

private class JsonReader(private val text: String, private val maxDepth: Int) {
    private var position = 0

    fun document(): Node {
        val value = value(depth = 0)
        skipWhitespace()
        if (position != text.length) reject(GroundedGenerationError.RECORD_INVALID)
        return value
    }

    private fun skipWhitespace() {
        while (position < text.length && text[position] in " \t\n\r") position++
    }

    private fun consume(c: Char): Boolean {
        if (position < text.length && text[position] == c) {
            position++
            return true
        }
        return false
    }

    private fun value(depth: Int): Node {
        skipWhitespace()
        if (depth > maxDepth || position >= text.length) reject(GroundedGenerationError.RECORD_INVALID)
        return when (text[position]) {
            '{' -> objectValue(depth)
            '[' -> arrayValue(depth)
            '"' -> Node.Str(string())
            't' -> literal("true", Node.Bool(true))
            'f' -> literal("false", Node.Bool(false))
            'n' -> literal("null", Node.Null)
            '-', in '0'..'9' -> integer()
            else -> reject(GroundedGenerationError.RECORD_INVALID)
        }
    }

    private fun objectValue(depth: Int): Node {
        position++
        val members = LinkedHashMap<String, Node>()
        skipWhitespace()
        if (consume('}')) return Node.Obj(members)
        while (true) {
            skipWhitespace()
            val key = string()
            if (members.containsKey(key)) reject(GroundedGenerationError.RECORD_INVALID)
            skipWhitespace()
            if (!consume(':')) reject(GroundedGenerationError.RECORD_INVALID)
            members[key] = value(depth + 1)
            skipWhitespace()
            if (consume('}')) return Node.Obj(members)
            if (!consume(',')) reject(GroundedGenerationError.RECORD_INVALID)
        }
    }

    private fun arrayValue(depth: Int): Node {
        position++
        val items = ArrayList<Node>()
        skipWhitespace()
        if (consume(']')) return Node.Arr(items)
        while (true) {
            items += value(depth + 1)
            skipWhitespace()
            if (consume(']')) return Node.Arr(items)
            if (!consume(',')) reject(GroundedGenerationError.RECORD_INVALID)
        }
    }

    private fun literal(word: String, node: Node): Node {
        if (!text.startsWith(word, position)) reject(GroundedGenerationError.RECORD_INVALID)
        position += word.length
        return node
    }

    private fun integer(): Node {
        val start = position
        consume('-')
        val digitsStart = position
        if (!consume('0')) {
            if (position >= text.length || text[position] !in '1'..'9') reject(GroundedGenerationError.RECORD_INVALID)
            while (position < text.length && text[position] in '0'..'9') position++
        }
        // Python parses fractions and exponents as floats, which the envelope refuses.
        if (position < text.length && text[position] in ".eE") reject(GroundedGenerationError.RECORD_INVALID)
        if (position - digitsStart > MAX_INTEGER_DIGITS) reject(GroundedGenerationError.RECORD_INVALID)
        return text.substring(start, position).toLongOrNull()?.let { Node.Num(it) } ?: Node.BigInt
    }

    private fun hex4(): Int {
        if (position + 4 > text.length) reject(GroundedGenerationError.RECORD_INVALID)
        var value = 0
        repeat(4) {
            val digit = Character.digit(text[position], 16)
            if (digit < 0 || text[position].code > 0x7F) reject(GroundedGenerationError.RECORD_INVALID)
            value = value * 16 + digit
            position++
        }
        return value
    }

    /** Strict JSON string; escapes decode to UTF-16 units, lone surrogates included, as in Python. */
    private fun string(): String {
        if (!consume('"')) reject(GroundedGenerationError.RECORD_INVALID)
        val out = StringBuilder()
        while (position < text.length) {
            val c = text[position++]
            when {
                c == '"' -> return out.toString()
                c == '\\' -> {
                    if (position >= text.length) reject(GroundedGenerationError.RECORD_INVALID)
                    when (text[position++]) {
                        '"' -> out.append('"')
                        '\\' -> out.append('\\')
                        '/' -> out.append('/')
                        'b' -> out.append('\b')
                        'f' -> out.append('\u000C')
                        'n' -> out.append('\n')
                        'r' -> out.append('\r')
                        't' -> out.append('\t')
                        'u' -> out.append(hex4().toChar())
                        else -> reject(GroundedGenerationError.RECORD_INVALID)
                    }
                }
                c < ' ' -> reject(GroundedGenerationError.RECORD_INVALID)
                else -> out.append(c)
            }
        }
        reject(GroundedGenerationError.RECORD_INVALID)
    }

    private companion object {
        /** Python's default limit on the digits of an integer it converts from text. */
        const val MAX_INTEGER_DIGITS = 4_300
    }
}
