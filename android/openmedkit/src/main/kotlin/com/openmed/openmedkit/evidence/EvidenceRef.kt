package com.openmed.openmedkit.evidence

import com.openmed.openmedkit.OpenMedCodedError
import com.openmed.openmedkit.OpenMedErrorCode
import com.openmed.openmedkit.UnicodeOffsetContract
import com.openmed.openmedkit.contract.OpenMedContractSpan
import com.openmed.openmedkit.contract.contractFailure
import java.math.BigInteger
import java.security.MessageDigest
import java.security.SecureRandom
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

/** What an [EvidenceRef] points at. */
enum class EvidenceRefKind(val wireName: String) {
    /** The whole artifact whose canonical bytes hash to [EvidenceRef.digest]. */
    DIGEST("digest"),

    /**
     * A `[start, end)` range of Unicode scalar offsets inside a text artifact;
     * [EvidenceRef.digest] is the digest of the covered text.
     */
    TEXT_SPAN("text_span"),
    ;

    companion object {
        /** The kind for [wireName], or `null` when it is not a known kind. */
        fun fromWireName(wireName: String): EvidenceRefKind? = entries.firstOrNull { it.wireName == wireName }
    }
}

/**
 * The half-open `[start, end)` range of Unicode scalar offsets a
 * [EvidenceRefKind.TEXT_SPAN] reference covers. [EvidenceRef] validates it.
 */
data class EvidenceRefLocation(val start: Long, val end: Long)

/** Why a decoded record's evidence differs from its wire form. */
enum class EvidenceDecodingNote(val wireName: String) {
    /**
     * The payload carried the 4.x free-form evidence mapping. It decoded as an
     * empty list; convert stored records with `openmed migrate`.
     */
    LEGACY_MAPPING("legacy_mapping"),
}

/** Stable reason codes of an [EvidenceRefException], shared with Python and Swift. */
enum class EvidenceRefReason(val code: String) {
    RECORD_INVALID("record_invalid"),
    FIELD_UNKNOWN("field_unknown"),
    FIELD_MISSING("field_missing"),
    FIELD_NULL("field_null"),
    SCHEMA_VERSION_UNSUPPORTED("schema_version_unsupported"),
    KIND_UNSUPPORTED("kind_unsupported"),
    TOKEN_INVALID("token_invalid"),
    DIGEST_INVALID("digest_invalid"),
    MEDIA_INVALID("media_invalid"),
    SCHEMA_INVALID("schema_invalid"),
    LOCATOR_INVALID("locator_invalid"),
    LOCATION_INVALID("location_invalid"),
    LOCATION_NOT_ALLOWED("location_not_allowed"),
}

/** The known member an [EvidenceRefException] names. */
enum class EvidenceRefField(val wireName: String) {
    SCHEMA_VERSION("schema_version"),
    KIND("kind"),
    EVIDENCE_TYPE("evidence_type"),
    DIGEST("digest"),
    MEDIA_TYPE("media_type"),
    EVIDENCE_SCHEMA("evidence_schema"),
    LOCATOR("locator"),
    LOCATION("location"),
}

/**
 * A value-free refusal of an [EvidenceRef]: the reason and field are the codes
 * Python's `EvidenceRefError` reports, and the message is `<field>: <reason>`
 * or `<reason>`. It never carries an input value.
 */
class EvidenceRefException(
    val reason: EvidenceRefReason,
    val field: EvidenceRefField? = null,
) : IllegalArgumentException(field?.let { "${it.wireName}: ${reason.code}" } ?: reason.code), OpenMedCodedError {
    override val errorCode: OpenMedErrorCode
        get() = OpenMedErrorCode.INPUT_ERROR
}

/**
 * A value-free reference to one piece of evidence (platform contract item E1).
 *
 * The Kotlin form of Python's `openmed.core.schemas.EvidenceRef` and of
 * `evidence_ref.schema.json`. A reference holds a controlled evidence type, a
 * `sha256:` or keyed `hmac-sha256:` digest of the referenced content and,
 * optionally, a media type, the schema identifier of the referenced document,
 * an opaque locator id and, for [EvidenceRefKind.TEXT_SPAN] references, the
 * half-open range of Unicode scalar offsets it covers. It never holds the
 * evidence itself, a path, a URL or a raw value.
 *
 * Span evidence in the Android kit is a list of references:
 * [OpenMedContractSpan.evidence] is `List<EvidenceRef>`, and the
 * de-identification paths attach one text locator per span. [canonicalJson]
 * writes the RFC 8785 bytes Python's `to_json()` writes, and [fromJson] accepts
 * and refuses exactly what Python's `from_json()` does, with the same reason
 * codes.
 */
class EvidenceRef private constructor(
    /** [EvidenceRefKind.DIGEST] or [EvidenceRefKind.TEXT_SPAN]. */
    val kind: EvidenceRefKind,
    /** Controlled token naming the evidence, for example `text`. */
    val evidenceType: String,
    /** `sha256:<hex>` or keyed `hmac-sha256:<hex>` digest of the content. */
    val digest: String,
    /** Optional IANA media type of the referenced bytes. */
    val mediaType: String?,
    /** Optional controlled schema identifier of the referenced document. */
    val evidenceSchema: String?,
    /** Optional opaque id of the artifact in a local store; never a path or URL. */
    val locator: String?,
    /** The covered range for [EvidenceRefKind.TEXT_SPAN]; `null` for a digest. */
    val location: EvidenceRefLocation?,
) {
    /** The record schema version, always [SCHEMA_VERSION]. */
    val schemaVersion: Int get() = SCHEMA_VERSION

    /** The RFC 8785 canonical JSON, identical to Python's `to_json()`. */
    fun canonicalJson(): String = strictJson().canonical()

    /** `sha256:` digest of [canonicalJson], Python's `ref_digest`. */
    val refDigest: String
        get() = sha256(canonicalJson().toByteArray(Charsets.UTF_8))

    /** The reference as a JSON object with the schema keys. */
    fun toJson(): JsonObject = strictJson().toJsonElement() as JsonObject

    internal fun strictJson(): StrictJson.Obj {
        val members = linkedMapOf<String, StrictJson>(
            "digest" to StrictJson.Str(digest),
            "evidence_type" to StrictJson.Str(evidenceType),
            "kind" to StrictJson.Str(kind.wireName),
            "schema_version" to StrictJson.Integer(BigInteger.valueOf(SCHEMA_VERSION.toLong())),
        )
        evidenceSchema?.let { members["evidence_schema"] = StrictJson.Str(it) }
        location?.let {
            members["location"] = StrictJson.Obj(
                linkedMapOf(
                    "end" to StrictJson.Integer(BigInteger.valueOf(it.end)),
                    "start" to StrictJson.Integer(BigInteger.valueOf(it.start)),
                ),
            )
        }
        locator?.let { members["locator"] = StrictJson.Str(it) }
        mediaType?.let { members["media_type"] = StrictJson.Str(it) }
        return StrictJson.Obj(members)
    }

    override fun equals(other: Any?): Boolean =
        other is EvidenceRef &&
            kind == other.kind &&
            evidenceType == other.evidenceType &&
            digest == other.digest &&
            mediaType == other.mediaType &&
            evidenceSchema == other.evidenceSchema &&
            locator == other.locator &&
            location == other.location

    override fun hashCode(): Int =
        listOf(kind, evidenceType, digest, mediaType, evidenceSchema, locator, location).hashCode()

    /** Kind, evidence type and range only; never the digest's source. */
    override fun toString(): String {
        val range = location?.let { " [${it.start}, ${it.end})" } ?: ""
        return "EvidenceRef(${kind.wireName}, $evidenceType$range)"
    }

    /** Decoded contract evidence: the references and, for a 4.x mapping, a note. */
    class ContractEvidence internal constructor(
        val refs: List<EvidenceRef>,
        val note: EvidenceDecodingNote?,
    )

    companion object {
        /** The record schema version this type reads and writes. */
        const val SCHEMA_VERSION: Int = 1

        /** The default evidence type of a text locator. */
        const val TEXT_EVIDENCE_TYPE: String = "text"

        /** The largest offset JSON numbers carry exactly (`2^53 - 1`). */
        const val MAX_OFFSET: Long = 9_007_199_254_740_991L

        private val knownKeys = EvidenceRefField.entries.map { it.wireName }.toSet()
        private val requiredFields = listOf(
            EvidenceRefField.DIGEST,
            EvidenceRefField.EVIDENCE_TYPE,
            EvidenceRefField.KIND,
            EvidenceRefField.SCHEMA_VERSION,
        )
        private val optionalFields = listOf(
            EvidenceRefField.EVIDENCE_SCHEMA,
            EvidenceRefField.LOCATION,
            EvidenceRefField.LOCATOR,
            EvidenceRefField.MEDIA_TYPE,
        )

        /** A stand-in that fails every grammar, so a mistyped member is refused at its own step. */
        private const val MISTYPED = "�"

        /**
         * Creates and validates a reference, checking members in the order
         * Python's `__post_init__` does.
         *
         * @throws EvidenceRefException naming the first invalid member.
         */
        @JvmStatic
        fun create(
            kind: EvidenceRefKind,
            evidenceType: String,
            digest: String,
            mediaType: String? = null,
            evidenceSchema: String? = null,
            locator: String? = null,
            location: EvidenceRefLocation? = null,
        ): EvidenceRef = validated(kind, evidenceType, digest, mediaType, evidenceSchema, locator, location, false)

        /** References a whole artifact by an existing digest. */
        @JvmStatic
        fun digest(
            digest: String,
            evidenceType: String,
            mediaType: String? = null,
            evidenceSchema: String? = null,
            locator: String? = null,
        ): EvidenceRef = create(
            kind = EvidenceRefKind.DIGEST,
            evidenceType = evidenceType,
            digest = digest,
            mediaType = mediaType,
            evidenceSchema = evidenceSchema,
            locator = locator,
        )

        /**
         * References the `[start, end)` range of Unicode scalar offsets whose
         * content hashes to [digest], typically a keyed `hmac-sha256:` text hash.
         */
        @JvmStatic
        fun textSpan(
            digest: String,
            start: Long,
            end: Long,
            evidenceType: String = TEXT_EVIDENCE_TYPE,
            locator: String? = null,
        ): EvidenceRef = create(
            kind = EvidenceRefKind.TEXT_SPAN,
            evidenceType = evidenceType,
            digest = digest,
            locator = locator,
            location = EvidenceRefLocation(start = start, end = end),
        )

        /**
         * A text locator whose digest is the keyed text hash of [surface]. The
         * covered text is hashed with [hmacTextHash] and dropped; it is never
         * stored.
         *
         * @param surface The text the range covers.
         * @param start Inclusive Unicode scalar start offset in the source text.
         * @param end Exclusive Unicode scalar end offset in the source text.
         * @param key HMAC key. The caller keeps custody of it.
         */
        @JvmStatic
        fun textSpanCovering(
            surface: String,
            start: Long,
            end: Long,
            key: ByteArray,
            evidenceType: String = TEXT_EVIDENCE_TYPE,
            locator: String? = null,
        ): EvidenceRef = textSpan(
            digest = hmacTextHash(surface = surface, key = key),
            start = start,
            end = end,
            evidenceType = evidenceType,
            locator = locator,
        )

        /**
         * `hmac-sha256:` of [surface] encoded as UTF-8, the form of Python's
         * `hmac_text_hash()` and of a span's `text_hash`.
         *
         * @throws IllegalArgumentException when [key] is empty.
         */
        @JvmStatic
        fun hmacTextHash(surface: String, key: ByteArray): String {
            require(key.isNotEmpty()) { "text hashing requires a non-empty HMAC key" }
            val mac = Mac.getInstance("HmacSHA256")
            mac.init(SecretKeySpec(key, "HmacSHA256"))
            return "hmac-sha256:" + hex(mac.doFinal(surface.toByteArray(Charsets.UTF_8)))
        }

        /**
         * Parses one reference from strict JSON. Duplicate members, floats,
         * unknown members, missing members and explicit `null` optional members
         * are refused, as Python's `EvidenceRef.from_json()` refuses them.
         *
         * @throws EvidenceRefException with Python's reason code.
         */
        @JvmStatic
        fun fromJson(text: String): EvidenceRef {
            val parsed = StrictJson.parse(text)
            if (parsed !is StrictJson.Obj || parsed.containsDecimal) {
                throw EvidenceRefException(EvidenceRefReason.RECORD_INVALID)
            }
            return fromObject(parsed)
        }

        /**
         * Validates a decoded JSON object like Python's `EvidenceRef.from_dict()`.
         *
         * @throws EvidenceRefException with Python's reason code.
         */
        @JvmStatic
        fun fromJson(element: JsonElement): EvidenceRef {
            val converted = StrictJson.from(element) as? StrictJson.Obj
                ?: throw EvidenceRefException(EvidenceRefReason.RECORD_INVALID)
            return fromObject(converted)
        }

        /**
         * Decodes a contract record's `evidence` member: a list of references, or
         * a 4.x free-form mapping read as an empty list with a decoding note.
         * Failures are value-free [OpenMedContractException]s.
         */
        @JvmStatic
        fun decodeContractEvidence(element: JsonElement, type: String, key: String): ContractEvidence {
            if (element is JsonObject) {
                return ContractEvidence(refs = emptyList(), note = EvidenceDecodingNote.LEGACY_MAPPING)
            }
            val items = element as? JsonArray ?: throw contractFailure(type, key, "expected_array")
            val refs = items.map { item ->
                try {
                    fromJson(item)
                } catch (error: EvidenceRefException) {
                    throw contractFailure(type, key, error.message ?: error.reason.code)
                }
            }
            return ContractEvidence(refs = refs, note = null)
        }

        /** Validates a parsed object in the order Python's `from_dict()` does. */
        internal fun fromObject(objectValue: StrictJson.Obj): EvidenceRef {
            val members = objectValue.members
            if (!knownKeys.containsAll(members.keys)) throw EvidenceRefException(EvidenceRefReason.FIELD_UNKNOWN)
            for (field in requiredFields) {
                if (field.wireName !in members) throw EvidenceRefException(EvidenceRefReason.FIELD_MISSING, field)
            }
            for (field in optionalFields) {
                if (members[field.wireName] == StrictJson.Null) {
                    throw EvidenceRefException(EvidenceRefReason.FIELD_NULL, field)
                }
            }
            var location: EvidenceRefLocation? = null
            var locationMalformed = false
            when (val raw = members["location"]) {
                null -> Unit
                is StrictJson.Obj -> {
                    // Member checks run last, as Python's location normalization does.
                    val start = raw.members["start"]?.longValue
                    val end = raw.members["end"]?.longValue
                    if (raw.members.keys == setOf("start", "end") && start != null && end != null) {
                        location = EvidenceRefLocation(start = start, end = end)
                    } else {
                        locationMalformed = true
                    }
                }
                else -> throw EvidenceRefException(EvidenceRefReason.LOCATION_INVALID, EvidenceRefField.LOCATION)
            }
            if (members["schema_version"]?.intValue != SCHEMA_VERSION) {
                throw EvidenceRefException(EvidenceRefReason.SCHEMA_VERSION_UNSUPPORTED, EvidenceRefField.SCHEMA_VERSION)
            }
            val kind = members["kind"]?.stringValue?.let(EvidenceRefKind::fromWireName)
                ?: throw EvidenceRefException(EvidenceRefReason.KIND_UNSUPPORTED, EvidenceRefField.KIND)
            return validated(
                kind = kind,
                evidenceType = members["evidence_type"].text(),
                digest = members["digest"].text(),
                mediaType = members["media_type"]?.let { it.stringValue ?: MISTYPED },
                evidenceSchema = members["evidence_schema"]?.let { it.stringValue ?: MISTYPED },
                locator = members["locator"]?.let { it.stringValue ?: MISTYPED },
                location = location,
                locationMalformed = locationMalformed,
            )
        }

        private fun StrictJson?.text(): String = this?.stringValue ?: MISTYPED

        private fun validated(
            kind: EvidenceRefKind,
            evidenceType: String,
            digest: String,
            mediaType: String?,
            evidenceSchema: String?,
            locator: String?,
            location: EvidenceRefLocation?,
            locationMalformed: Boolean,
        ): EvidenceRef {
            require(ContractGrammar.TOKEN, evidenceType, EvidenceRefField.EVIDENCE_TYPE, EvidenceRefReason.TOKEN_INVALID)
            require(ContractGrammar.DIGEST, digest, EvidenceRefField.DIGEST, EvidenceRefReason.DIGEST_INVALID)
            mediaType?.let {
                require(ContractGrammar.MEDIA_TYPE, it, EvidenceRefField.MEDIA_TYPE, EvidenceRefReason.MEDIA_INVALID)
            }
            evidenceSchema?.let {
                require(ContractGrammar.SCHEMA_ID, it, EvidenceRefField.EVIDENCE_SCHEMA, EvidenceRefReason.SCHEMA_INVALID)
            }
            locator?.let {
                require(ContractGrammar.LOCATOR, it, EvidenceRefField.LOCATOR, EvidenceRefReason.LOCATOR_INVALID)
            }
            when (kind) {
                EvidenceRefKind.DIGEST -> if (location != null || locationMalformed) {
                    throw EvidenceRefException(EvidenceRefReason.LOCATION_NOT_ALLOWED, EvidenceRefField.LOCATION)
                }
                EvidenceRefKind.TEXT_SPAN -> if (
                    locationMalformed ||
                    location == null ||
                    location.start < 0 ||
                    location.start >= location.end ||
                    location.end > MAX_OFFSET
                ) {
                    throw EvidenceRefException(EvidenceRefReason.LOCATION_INVALID, EvidenceRefField.LOCATION)
                }
            }
            return EvidenceRef(kind, evidenceType, digest, mediaType, evidenceSchema, locator, location)
        }

        private fun require(
            grammar: ContractGrammar,
            value: String,
            field: EvidenceRefField,
            reason: EvidenceRefReason,
        ) {
            if (!grammar.matches(value)) throw EvidenceRefException(reason, field)
        }

        /**
         * The per-process key the kit uses for text locators when the caller
         * supplies none, like Python's per-pipeline key: digests stay stable
         * within one process and cannot be linked across processes.
         */
        private val processTextKey: ByteArray = ByteArray(32).also { SecureRandom().nextBytes(it) }

        /**
         * A text locator for the `[start, end)` Unicode scalar range of
         * [source], keyed with the per-process key; `null` when the range is
         * empty or out of bounds.
         */
        internal fun processTextLocator(source: String, start: Int, end: Int): EvidenceRef? {
            if (start < 0 || start >= end || end > UnicodeOffsetContract.scalarLength(source)) return null
            return processTextLocatorForSurface(
                surface = UnicodeOffsetContract.substring(source, start, end),
                start = start,
                end = end,
            )
        }

        /**
         * A text locator for a range whose covered text is [surface], keyed with
         * the per-process key; `null` when the range is empty or negative.
         */
        internal fun processTextLocatorForSurface(surface: String, start: Int, end: Int): EvidenceRef? {
            if (start < 0 || start >= end) return null
            return textSpanCovering(
                surface = surface,
                start = start.toLong(),
                end = end.toLong(),
                key = processTextKey,
            )
        }

        internal fun sha256(bytes: ByteArray): String =
            "sha256:" + hex(MessageDigest.getInstance("SHA-256").digest(bytes))

        internal fun hex(bytes: ByteArray): String {
            val out = StringBuilder(bytes.size * 2)
            for (byte in bytes) {
                out.append(Character.forDigit((byte.toInt() shr 4) and 0xf, 16))
                out.append(Character.forDigit(byte.toInt() and 0xf, 16))
            }
            return out.toString()
        }
    }
}

/** The ASCII grammars of the shared contract records, checked by whole match. */
internal enum class ContractGrammar(pattern: String) {
    TOKEN("[a-z][a-z0-9_]{0,63}"),
    DIGEST("(?:sha256|hmac-sha256):[0-9a-f]{64}"),
    SCHEMA_ID("[a-z][a-z0-9_.-]{0,127}"),
    MEDIA_TYPE("(?=.{3,127}\\z)[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*"),
    LOCATOR("[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}"),

    /** A dotted receipt type such as `deidentification`. */
    RECEIPT_TYPE("(?=.{1,128}\\z)[a-z][a-z0-9_]*(?:\\.[a-z0-9_]+)*"),

    /** A receipt map key such as `entities.FIRST_NAME`. */
    RECEIPT_KEY("[a-z][a-z0-9_]{0,63}(?:\\.[A-Za-z0-9_]{1,64}){0,3}"),
    COUNT_BAND("[a-z0-9][a-z0-9_.+-]{0,63}"),
    LABEL("[a-z0-9][a-z0-9_.:+-]{0,127}"),
    VERSION("[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"),
    TIMESTAMP("[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"),
    KEY_ID("[A-Za-z0-9][A-Za-z0-9._:-]{0,127}"),
    SIGNATURE_VALUE("[0-9a-f]{64}"),
    REVISION("[0-9a-f]{7,64}"),

    /** A hub-style model id (`org/name`), before it becomes a receipt label. */
    HUB_MODEL_ID("[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?"),
    ;

    private val regex = Regex(pattern)

    /** Whether every character of [value] is ASCII and the grammar matches all of it. */
    fun matches(value: String): Boolean = value.all { it.code < 0x80 } && regex.matches(value)
}
