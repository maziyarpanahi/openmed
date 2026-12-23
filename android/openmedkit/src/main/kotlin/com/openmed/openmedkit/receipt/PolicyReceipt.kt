package com.openmed.openmedkit.receipt

import com.openmed.openmedkit.OpenMedCodedError
import com.openmed.openmedkit.OpenMedErrorCode
import com.openmed.openmedkit.evidence.ContractGrammar
import com.openmed.openmedkit.evidence.EvidenceRef
import com.openmed.openmedkit.evidence.EvidenceRefException
import com.openmed.openmedkit.evidence.StrictJson
import java.math.BigInteger
import java.security.MessageDigest
import java.util.Collections
import java.util.TreeMap
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec
import kotlinx.serialization.json.JsonObject

/** Stable reason codes of a [PolicyReceiptException], shared with Python and Swift. */
enum class PolicyReceiptReason(val code: String) {
    RECORD_INVALID("record_invalid"),
    FIELD_UNKNOWN("field_unknown"),
    FIELD_MISSING("field_missing"),
    MAPPING_INVALID("mapping_invalid"),
    TOO_MANY_ENTRIES("too_many_entries"),
    KEY_INVALID("key_invalid"),
    COUNT_INVALID("count_invalid"),
    BAND_INVALID("band_invalid"),
    DIGEST_INVALID("digest_invalid"),
    LABEL_INVALID("label_invalid"),
    FLAG_INVALID("flag_invalid"),
    REASON_CODES_INVALID("reason_codes_invalid"),
    REASON_CODE_INVALID("reason_code_invalid"),
    EVIDENCE_INVALID("evidence_invalid"),
    TIMESTAMP_INVALID("timestamp_invalid"),
    SIGNATURE_INVALID("signature_invalid"),
    KEY_ID_INVALID("key_id_invalid"),
    SIGNATURE_ALGORITHM_UNSUPPORTED("signature_algorithm_unsupported"),
    SCHEMA_VERSION_UNSUPPORTED("schema_version_unsupported"),
    TOKEN_INVALID("token_invalid"),
    SCHEMA_INVALID("schema_invalid"),
    VERSION_INVALID("version_invalid"),
    RECORD_NOT_CANONICAL("record_not_canonical"),
    SIGNING_KEY_MISSING("signing_key_missing"),
}

/** The known member a [PolicyReceiptException] names. */
enum class PolicyReceiptField(val wireName: String) {
    COUNT_BANDS("count_bands"),
    COUNTS("counts"),
    DECISION("decision"),
    DIGESTS("digests"),
    EVIDENCE("evidence"),
    FLAGS("flags"),
    ISSUED_AT("issued_at"),
    LABELS("labels"),
    POLICY("policy"),
    REASON_CODES("reason_codes"),
    RECEIPT_TYPE("receipt_type"),
    SCHEMA_VERSION("schema_version"),
    SIGNATURE("signature"),
    SOURCE_SCHEMA("source_schema"),
    POLICY_DIGEST("policy.digest"),
    POLICY_ID("policy.policy_id"),
    POLICY_VERSION("policy.version"),
    SIGNATURE_ALGORITHM("signature.algorithm"),
    SIGNATURE_KEY_ID("signature.key_id"),
    SIGNATURE_VALUE("signature.value"),
    ;

    internal companion object {
        fun fromWireName(wireName: String): PolicyReceiptField? = entries.firstOrNull { it.wireName == wireName }
    }
}

/**
 * A value-free refusal of a [PolicyReceipt]: the reason and field are the codes
 * Python's `PolicyReceiptError` reports, and the message is `<field>: <reason>`
 * or `<reason>`. It never carries an input value.
 */
class PolicyReceiptException(
    val reason: PolicyReceiptReason,
    val field: PolicyReceiptField? = null,
) : IllegalArgumentException(field?.let { "${it.wireName}: ${reason.code}" } ?: reason.code), OpenMedCodedError {
    override val errorCode: OpenMedErrorCode
        get() = OpenMedErrorCode.INPUT_ERROR
}

/**
 * The policy a receipt was produced under, validated as Python's
 * `ReceiptPolicy`.
 *
 * @property policyId Controlled policy identifier, such as `hipaa_safe_harbor`.
 * @property version Policy version, such as `1`.
 * @property digest Digest of the resolved policy document.
 * @throws PolicyReceiptException for a malformed member, naming the field only.
 */
data class ReceiptPolicy(
    val policyId: String,
    val version: String? = null,
    val digest: String? = null,
) {
    init {
        PolicyReceipt.require(
            ContractGrammar.SCHEMA_ID,
            policyId,
            PolicyReceiptField.POLICY_ID,
            PolicyReceiptReason.TOKEN_INVALID,
        )
        version?.let {
            PolicyReceipt.require(
                ContractGrammar.VERSION,
                it,
                PolicyReceiptField.POLICY_VERSION,
                PolicyReceiptReason.VERSION_INVALID,
            )
        }
        digest?.let {
            PolicyReceipt.require(
                ContractGrammar.DIGEST,
                it,
                PolicyReceiptField.POLICY_DIGEST,
                PolicyReceiptReason.DIGEST_INVALID,
            )
        }
    }

    internal fun strictJson(): StrictJson = StrictJson.Obj(
        linkedMapOf(
            "digest" to (digest?.let { StrictJson.Str(it) } ?: StrictJson.Null),
            "policy_id" to StrictJson.Str(policyId),
            "version" to (version?.let { StrictJson.Str(it) } ?: StrictJson.Null),
        ),
    )

    internal companion object {
        /** `null` for JSON `null`, else a strictly parsed `policy` object. */
        fun parse(value: StrictJson): ReceiptPolicy? {
            if (value == StrictJson.Null) return null
            val members = PolicyReceipt.exactMembers(value, POLICY_FIELDS, PolicyReceiptField.POLICY)
            return ReceiptPolicy(
                policyId = PolicyReceipt.text(members.getValue("policy_id")),
                version = PolicyReceipt.optionalText(members.getValue("version")),
                digest = PolicyReceipt.optionalText(members.getValue("digest")),
            )
        }

        private val POLICY_FIELDS = listOf("digest", "policy_id", "version")
    }
}

/**
 * HMAC-SHA256 signature over a receipt's unsigned canonical bytes.
 *
 * @property keyId Non-secret identifier of the signing key.
 * @property value 64 lowercase hex digits.
 */
class ReceiptSignature internal constructor(
    val keyId: String,
    val value: String,
) {
    /** Always [PolicyReceipt.SIGNATURE_ALGORITHM]. */
    val algorithm: String get() = PolicyReceipt.SIGNATURE_ALGORITHM

    internal fun strictJson(): StrictJson = StrictJson.Obj(
        linkedMapOf(
            "algorithm" to StrictJson.Str(algorithm),
            "key_id" to StrictJson.Str(keyId),
            "value" to StrictJson.Str(value),
        ),
    )

    override fun equals(other: Any?): Boolean =
        other is ReceiptSignature && keyId == other.keyId && value == other.value

    override fun hashCode(): Int = 31 * keyId.hashCode() + value.hashCode()

    /** Algorithm and key id only. */
    override fun toString(): String = "ReceiptSignature($algorithm, $keyId)"

    internal companion object {
        /** `null` for JSON `null`, else a strictly parsed `signature` object. */
        fun parse(value: StrictJson): ReceiptSignature? {
            if (value == StrictJson.Null) return null
            val members = PolicyReceipt.exactMembers(value, SIGNATURE_FIELDS, PolicyReceiptField.SIGNATURE)
            val keyId = PolicyReceipt.text(members.getValue("key_id"))
            PolicyReceipt.require(
                ContractGrammar.KEY_ID,
                keyId,
                PolicyReceiptField.SIGNATURE_KEY_ID,
                PolicyReceiptReason.KEY_ID_INVALID,
            )
            if (members.getValue("algorithm").stringValue != PolicyReceipt.SIGNATURE_ALGORITHM) {
                throw PolicyReceiptException(
                    PolicyReceiptReason.SIGNATURE_ALGORITHM_UNSUPPORTED,
                    PolicyReceiptField.SIGNATURE,
                )
            }
            val mac = PolicyReceipt.text(members.getValue("value"))
            PolicyReceipt.require(
                ContractGrammar.SIGNATURE_VALUE,
                mac,
                PolicyReceiptField.SIGNATURE_VALUE,
                PolicyReceiptReason.SIGNATURE_INVALID,
            )
            return ReceiptSignature(keyId = keyId, value = mac)
        }

        private val SIGNATURE_FIELDS = listOf("algorithm", "key_id", "value")
    }
}

/** Python's policy-receipt verification reason codes. */
enum class PolicyReceiptVerificationReason(val code: String) {
    VERIFIED("verified"),
    RECEIPT_INVALID("receipt_invalid"),
    RECEIPT_UNSIGNED("receipt_unsigned"),
    SIGNATURE_ALGORITHM_UNSUPPORTED("signature_algorithm_unsupported"),
    SIGNATURE_KEY_MISMATCH("signature_key_mismatch"),
    SIGNATURE_MISMATCH("signature_mismatch"),
}

/**
 * The outcome of [ReceiptVerifier.verifyPolicyReceipt].
 *
 * @property reason Why the receipt did or did not verify.
 * @property keyId The key id recorded on the receipt, when it parsed and was signed.
 * @property receiptDigest The receipt's [PolicyReceipt.receiptDigest], when it parsed.
 */
class PolicyReceiptVerification internal constructor(
    val reason: PolicyReceiptVerificationReason,
    val keyId: String? = null,
    val receiptDigest: String? = null,
) {
    /** Whether the signature verifies. */
    val isValid: Boolean get() = reason == PolicyReceiptVerificationReason.VERIFIED

    override fun equals(other: Any?): Boolean =
        other is PolicyReceiptVerification &&
            reason == other.reason &&
            keyId == other.keyId &&
            receiptDigest == other.receiptDigest

    override fun hashCode(): Int = listOf(reason, keyId, receiptDigest).hashCode()

    /** The reason code only. */
    override fun toString(): String = "PolicyReceiptVerification(${reason.code})"
}

/**
 * A value-free receipt for one policy-governed operation (platform contract item P1).
 *
 * The Kotlin form of Python's `openmed.core.schemas.PolicyReceipt` and of
 * `policy_receipt.schema.json`. A receipt records that an operation happened
 * and what it decided with controlled codes, counts, count bands, digests,
 * labels, flags and [EvidenceRef] values only. It never holds source text,
 * replacements, identifiers, paths or credentials.
 *
 * Every Android de-identification result carries one
 * (`PolicyDeidentificationResult.receipt`, `DeidentifyResult.receipt`).
 * [canonicalJson] writes the RFC 8785 bytes Python's `to_json()` writes,
 * [fromJson] accepts and refuses exactly what Python's `from_json()` does with
 * the same reason codes, and a receipt signed with a caller-supplied key
 * verifies with [ReceiptVerifier.verifyPolicyReceipt] and with Python's
 * `verify_policy_receipt`.
 */
class PolicyReceipt private constructor(
    /** Dotted controlled name of what the receipt attests, such as `deidentification`. */
    val receiptType: String,
    /** Controlled outcome token, such as `completed`. */
    val decision: String,
    /** Schema identifier of the record the receipt describes. */
    val sourceSchema: String?,
    /** The policy the operation ran under. */
    val policy: ReceiptPolicy?,
    /** Controlled reason codes, sorted and unique. */
    val reasonCodes: List<String>,
    /** Non-negative counts keyed by controlled names, sorted by key. */
    val counts: Map<String, Long>,
    /** Coarse count bands keyed by controlled names. */
    val countBands: Map<String, String>,
    /** `sha256:` or keyed `hmac-sha256:` digests keyed by controlled names. */
    val digests: Map<String, String>,
    /** Lowercase controlled labels keyed by controlled names. */
    val labels: Map<String, String>,
    /** Booleans keyed by controlled names. */
    val flags: Map<String, Boolean>,
    /** Value-free evidence references, in canonical order. */
    val evidence: List<EvidenceRef>,
    /** Caller-supplied UTC time (`YYYY-MM-DDTHH:MM:SSZ`); the kit never reads a clock for it. */
    val issuedAt: String?,
    /** HMAC-SHA256 signature over the unsigned canonical bytes. */
    val signature: ReceiptSignature?,
) {
    /** The envelope schema version, always [SCHEMA_VERSION]. */
    val schemaVersion: Int get() = SCHEMA_VERSION

    /** Whether a signature is attached (not whether it verifies). */
    val isSigned: Boolean get() = signature != null

    /** The RFC 8785 canonical JSON, including `signature`; identical to Python's `to_json()`. */
    fun canonicalJson(): String = strictJson(signed = true).canonical()

    /** The canonical JSON without `signature`: the signed payload. */
    fun unsignedCanonicalJson(): String = strictJson(signed = false).canonical()

    /**
     * `sha256:` digest of [unsignedCanonicalJson], Python's `receipt_digest`.
     *
     * It identifies the content whether or not, and with which key, the
     * receipt was signed.
     */
    val receiptDigest: String
        get() = EvidenceRef.sha256(unsignedCanonicalJson().toByteArray(Charsets.UTF_8))

    /** The receipt as a JSON object with every schema member. */
    fun toJson(): JsonObject = strictJson(signed = true).toJsonElement() as JsonObject

    /**
     * A copy signed with a caller-supplied HMAC-SHA256 key.
     *
     * @param key Non-empty key bytes; the kit never supplies one.
     * @param keyId Non-secret identifier recorded next to the signature.
     * @throws PolicyReceiptException `signing_key_missing` for an empty key,
     *   `key_id_invalid` for a malformed key id.
     */
    fun signed(key: ByteArray, keyId: String): PolicyReceipt {
        if (key.isEmpty()) throw PolicyReceiptException(PolicyReceiptReason.SIGNING_KEY_MISSING)
        require(ContractGrammar.KEY_ID, keyId, PolicyReceiptField.SIGNATURE_KEY_ID, PolicyReceiptReason.KEY_ID_INVALID)
        return signedUnchecked(key, keyId)
    }

    internal fun signedUnchecked(key: ByteArray, keyId: String): PolicyReceipt =
        replacingSignature(ReceiptSignature(keyId = keyId, value = EvidenceRef.hex(hmac(key, unsignedBytes()))))

    /** A copy without a signature. */
    fun unsigned(): PolicyReceipt = replacingSignature(null)

    /**
     * Verifies the signature offline with [key]; see [ReceiptVerifier.verifyPolicyReceipt].
     *
     * @throws PolicyReceiptException `signing_key_missing` for an empty key.
     */
    @JvmOverloads
    fun verify(key: ByteArray, keyId: String? = null): PolicyReceiptVerification =
        ReceiptVerifier.verifyPolicyReceipt(canonicalJson(), key, keyId)

    internal fun unsignedBytes(): ByteArray = unsignedCanonicalJson().toByteArray(Charsets.UTF_8)

    private fun replacingSignature(signature: ReceiptSignature?): PolicyReceipt = PolicyReceipt(
        receiptType = receiptType,
        decision = decision,
        sourceSchema = sourceSchema,
        policy = policy,
        reasonCodes = reasonCodes,
        counts = counts,
        countBands = countBands,
        digests = digests,
        labels = labels,
        flags = flags,
        evidence = evidence,
        issuedAt = issuedAt,
        signature = signature,
    )

    private fun strictJson(signed: Boolean): StrictJson.Obj {
        fun <V> map(values: Map<String, V>, encode: (V) -> StrictJson): StrictJson =
            StrictJson.Obj(values.mapValuesTo(LinkedHashMap()) { encode(it.value) })
        fun optional(value: String?): StrictJson = value?.let { StrictJson.Str(it) } ?: StrictJson.Null
        val members = linkedMapOf(
            "count_bands" to map(countBands) { StrictJson.Str(it) },
            "counts" to map(counts) { StrictJson.Integer(BigInteger.valueOf(it)) },
            "decision" to StrictJson.Str(decision),
            "digests" to map(digests) { StrictJson.Str(it) },
            "evidence" to StrictJson.Arr(evidence.map { it.strictJson() }),
            "flags" to map(flags) { StrictJson.Bool(it) },
            "issued_at" to optional(issuedAt),
            "labels" to map(labels) { StrictJson.Str(it) },
            "policy" to (policy?.strictJson() ?: StrictJson.Null),
            "reason_codes" to StrictJson.Arr(reasonCodes.map { StrictJson.Str(it) }),
            "receipt_type" to StrictJson.Str(receiptType),
            "schema_version" to StrictJson.Integer(BigInteger.valueOf(SCHEMA_VERSION.toLong())),
            "source_schema" to optional(sourceSchema),
        )
        if (signed) members["signature"] = signature?.strictJson() ?: StrictJson.Null
        return StrictJson.Obj(members)
    }

    override fun equals(other: Any?): Boolean = other is PolicyReceipt && canonicalJson() == other.canonicalJson()

    override fun hashCode(): Int = canonicalJson().hashCode()

    /** Type, decision and signing state only. */
    override fun toString(): String =
        "PolicyReceipt($receiptType, $decision, ${if (isSigned) "signed" else "unsigned"})"

    companion object {
        /** The envelope schema version this type reads and writes. */
        const val SCHEMA_VERSION: Int = 1

        /** The only signature algorithm. */
        const val SIGNATURE_ALGORITHM: String = "HMAC-SHA256"

        /** The most entries a map or the evidence list may hold. */
        const val MAX_ENTRIES: Int = 256

        /** The most distinct reason codes a receipt may hold. */
        const val MAX_REASON_CODES: Int = 64

        /** The largest count JSON numbers carry exactly (`2^53 - 1`). */
        const val MAX_COUNT: Long = 9_007_199_254_740_991L

        /** `deidentification`: the receipt type of de-identification results. */
        const val DEIDENTIFICATION_RECEIPT_TYPE: String = "deidentification"

        /** The schema identifier de-identification receipts name as their source. */
        const val DEIDENTIFICATION_SOURCE_SCHEMA: String = "openmed.deidentification_result.v1"

        private const val MISTYPED = "�"

        private val FIELD_NAMES = listOf(
            "count_bands", "counts", "decision", "digests", "evidence", "flags", "issued_at", "labels", "policy",
            "reason_codes", "receipt_type", "schema_version", "signature", "source_schema",
        )

        /**
         * Creates an unsigned receipt, validated as Python's constructor does.
         *
         * Reason codes are stored sorted and unique, maps sorted by key, and
         * evidence in canonical order without duplicates.
         *
         * @throws PolicyReceiptException naming the field and reason, never the value.
         */
        @JvmStatic
        fun create(
            receiptType: String,
            decision: String,
            sourceSchema: String? = null,
            policy: ReceiptPolicy? = null,
            reasonCodes: List<String> = emptyList(),
            counts: Map<String, Long> = emptyMap(),
            countBands: Map<String, String> = emptyMap(),
            digests: Map<String, String> = emptyMap(),
            labels: Map<String, String> = emptyMap(),
            flags: Map<String, Boolean> = emptyMap(),
            evidence: List<EvidenceRef> = emptyList(),
            issuedAt: String? = null,
        ): PolicyReceipt {
            require(
                ContractGrammar.RECEIPT_TYPE,
                receiptType,
                PolicyReceiptField.RECEIPT_TYPE,
                PolicyReceiptReason.TOKEN_INVALID,
            )
            require(ContractGrammar.TOKEN, decision, PolicyReceiptField.DECISION, PolicyReceiptReason.TOKEN_INVALID)
            sourceSchema?.let {
                require(
                    ContractGrammar.SCHEMA_ID,
                    it,
                    PolicyReceiptField.SOURCE_SCHEMA,
                    PolicyReceiptReason.SCHEMA_INVALID,
                )
            }
            val codes = reasonCodes(reasonCodes)
            keys(counts.keys, PolicyReceiptField.COUNTS)
            if (!counts.values.all { it in 0..MAX_COUNT }) {
                throw PolicyReceiptException(PolicyReceiptReason.COUNT_INVALID, PolicyReceiptField.COUNTS)
            }
            stringMap(
                countBands,
                PolicyReceiptField.COUNT_BANDS,
                ContractGrammar.COUNT_BAND,
                PolicyReceiptReason.BAND_INVALID,
            )
            stringMap(digests, PolicyReceiptField.DIGESTS, ContractGrammar.DIGEST, PolicyReceiptReason.DIGEST_INVALID)
            stringMap(labels, PolicyReceiptField.LABELS, ContractGrammar.LABEL, PolicyReceiptReason.LABEL_INVALID)
            keys(flags.keys, PolicyReceiptField.FLAGS)
            val refs = canonicalEvidence(evidence)
            issuedAt?.let {
                require(
                    ContractGrammar.TIMESTAMP,
                    it,
                    PolicyReceiptField.ISSUED_AT,
                    PolicyReceiptReason.TIMESTAMP_INVALID,
                )
            }
            return unchecked(
                receiptType = receiptType,
                decision = decision,
                sourceSchema = sourceSchema,
                policy = policy,
                reasonCodes = codes,
                counts = counts,
                countBands = countBands,
                digests = digests,
                labels = labels,
                flags = flags,
                evidence = refs,
                issuedAt = issuedAt,
            )
        }

        /**
         * Parses strict receipt JSON exactly as Python's `PolicyReceipt.from_json()`.
         *
         * Duplicate members, float literals, unknown or missing members, members
         * that fail their grammar and a wire form that is not already canonical
         * (unsorted reason codes or evidence) are refused.
         *
         * @throws PolicyReceiptException with Python's reason code and field; never the value.
         */
        @JvmStatic
        fun fromJson(json: String): PolicyReceipt {
            val parsed = StrictJson.parse(json)
            if (parsed == null || parsed.containsDecimal) {
                throw PolicyReceiptException(PolicyReceiptReason.RECORD_INVALID)
            }
            return parse(parsed)
        }

        /** Stores members that are already valid; maps are sorted here. */
        internal fun unchecked(
            receiptType: String,
            decision: String,
            sourceSchema: String?,
            policy: ReceiptPolicy?,
            reasonCodes: List<String>,
            counts: Map<String, Long>,
            countBands: Map<String, String>,
            digests: Map<String, String>,
            labels: Map<String, String>,
            flags: Map<String, Boolean>,
            evidence: List<EvidenceRef>,
            issuedAt: String?,
            signature: ReceiptSignature? = null,
        ): PolicyReceipt = PolicyReceipt(
            receiptType = receiptType,
            decision = decision,
            sourceSchema = sourceSchema,
            policy = policy,
            reasonCodes = Collections.unmodifiableList(reasonCodes.toList()),
            counts = sorted(counts),
            countBands = sorted(countBands),
            digests = sorted(digests),
            labels = sorted(labels),
            flags = sorted(flags),
            evidence = Collections.unmodifiableList(evidence.toList()),
            issuedAt = issuedAt,
            signature = signature,
        )

        /** Validates a parsed document in the order Python's `from_dict()` does. */
        private fun parse(document: StrictJson): PolicyReceipt {
            val members = exactMembers(document, FIELD_NAMES, null)
            val rawEvidence = members.getValue("evidence") as? StrictJson.Arr
                ?: throw PolicyReceiptException(PolicyReceiptReason.EVIDENCE_INVALID, PolicyReceiptField.EVIDENCE)
            val rawCodes = members.getValue("reason_codes") as? StrictJson.Arr
                ?: throw PolicyReceiptException(
                    PolicyReceiptReason.REASON_CODES_INVALID,
                    PolicyReceiptField.REASON_CODES,
                )
            val refs = rawEvidence.items.map { item ->
                try {
                    EvidenceRef.fromObject(item as? StrictJson.Obj ?: throw invalidEvidence())
                } catch (error: EvidenceRefException) {
                    throw invalidEvidence()
                }
            }
            val policy = ReceiptPolicy.parse(members.getValue("policy"))
            val maps = MAP_FIELDS.associateWith { field ->
                members.getValue(field.wireName) as? StrictJson.Obj
                    ?: throw PolicyReceiptException(PolicyReceiptReason.MAPPING_INVALID, field)
            }
            val signature = ReceiptSignature.parse(members.getValue("signature"))
            if (members.getValue("schema_version").intValue != SCHEMA_VERSION) {
                throw PolicyReceiptException(
                    PolicyReceiptReason.SCHEMA_VERSION_UNSUPPORTED,
                    PolicyReceiptField.SCHEMA_VERSION,
                )
            }
            val receiptType = text(members.getValue("receipt_type"))
            require(
                ContractGrammar.RECEIPT_TYPE,
                receiptType,
                PolicyReceiptField.RECEIPT_TYPE,
                PolicyReceiptReason.TOKEN_INVALID,
            )
            val decision = text(members.getValue("decision"))
            require(ContractGrammar.TOKEN, decision, PolicyReceiptField.DECISION, PolicyReceiptReason.TOKEN_INVALID)
            val sourceSchema = optionalText(members.getValue("source_schema"))
            sourceSchema?.let {
                require(
                    ContractGrammar.SCHEMA_ID,
                    it,
                    PolicyReceiptField.SOURCE_SCHEMA,
                    PolicyReceiptReason.SCHEMA_INVALID,
                )
            }
            val wireCodes = rawCodes.items.map { text(it) }
            val codes = reasonCodes(wireCodes)
            val counts = parsedMap(maps.getValue(PolicyReceiptField.COUNTS), PolicyReceiptField.COUNTS) { value ->
                (value as? StrictJson.Integer)?.value
                    ?.takeIf { it.signum() >= 0 && it <= BigInteger.valueOf(MAX_COUNT) }
                    ?.toLong()
            }
            val countBands = parsedStrings(maps, PolicyReceiptField.COUNT_BANDS, ContractGrammar.COUNT_BAND)
            val digests = parsedStrings(maps, PolicyReceiptField.DIGESTS, ContractGrammar.DIGEST)
            val labels = parsedStrings(maps, PolicyReceiptField.LABELS, ContractGrammar.LABEL)
            val flags = parsedMap(maps.getValue(PolicyReceiptField.FLAGS), PolicyReceiptField.FLAGS) { value ->
                (value as? StrictJson.Bool)?.value
            }
            val canonicalRefs = canonicalEvidence(refs)
            val issuedAt = optionalText(members.getValue("issued_at"))
            issuedAt?.let {
                require(
                    ContractGrammar.TIMESTAMP,
                    it,
                    PolicyReceiptField.ISSUED_AT,
                    PolicyReceiptReason.TIMESTAMP_INVALID,
                )
            }
            if (wireCodes != codes || refs.map { it.canonicalJson() } != canonicalRefs.map { it.canonicalJson() }) {
                // Signed bytes must equal re-serialized bytes, so the wire form
                // must already be canonical: sorted, unique codes and references.
                throw PolicyReceiptException(PolicyReceiptReason.RECORD_NOT_CANONICAL)
            }
            return unchecked(
                receiptType = receiptType,
                decision = decision,
                sourceSchema = sourceSchema,
                policy = policy,
                reasonCodes = codes,
                counts = counts,
                countBands = countBands,
                digests = digests,
                labels = labels,
                flags = flags,
                evidence = canonicalRefs,
                issuedAt = issuedAt,
                signature = signature,
            )
        }

        private val MAP_FIELDS = listOf(
            PolicyReceiptField.COUNTS,
            PolicyReceiptField.COUNT_BANDS,
            PolicyReceiptField.DIGESTS,
            PolicyReceiptField.LABELS,
            PolicyReceiptField.FLAGS,
        )

        private fun invalidEvidence() =
            PolicyReceiptException(PolicyReceiptReason.EVIDENCE_INVALID, PolicyReceiptField.EVIDENCE)

        /**
         * The members of an object that has exactly [names].
         *
         * Python's `_exact_fields`: a non-object is `record_invalid`, an unknown
         * member fails first (naming only the enclosing object), then the first
         * missing member in sorted order.
         */
        internal fun exactMembers(
            value: StrictJson,
            names: List<String>,
            context: PolicyReceiptField?,
        ): Map<String, StrictJson> {
            val members = (value as? StrictJson.Obj)?.members
                ?: throw PolicyReceiptException(PolicyReceiptReason.RECORD_INVALID, context)
            if (!names.containsAll(members.keys)) throw PolicyReceiptException(
                PolicyReceiptReason.FIELD_UNKNOWN,
                context,
            )
            for (name in names.sorted()) {
                if (name !in members) {
                    val qualified = context?.let { "${it.wireName}.$name" } ?: name
                    throw PolicyReceiptException(
                        PolicyReceiptReason.FIELD_MISSING,
                        PolicyReceiptField.fromWireName(qualified),
                    )
                }
            }
            return members
        }

        internal fun require(
            grammar: ContractGrammar,
            value: String,
            field: PolicyReceiptField,
            reason: PolicyReceiptReason,
        ) {
            if (!grammar.matches(value)) throw PolicyReceiptException(reason, field)
        }

        /** The string, or a non-ASCII stand-in that fails every grammar. */
        internal fun text(value: StrictJson): String = value.stringValue ?: MISTYPED

        /** `null` for JSON `null`, else [text]. */
        internal fun optionalText(value: StrictJson): String? = if (value == StrictJson.Null) null else text(value)

        private fun reasonCodes(codes: List<String>): List<String> {
            if (!codes.all(ContractGrammar.TOKEN::matches)) {
                throw PolicyReceiptException(PolicyReceiptReason.REASON_CODE_INVALID, PolicyReceiptField.REASON_CODES)
            }
            val unique = codes.toSortedSet().toList()
            if (unique.size > MAX_REASON_CODES) {
                throw PolicyReceiptException(PolicyReceiptReason.TOO_MANY_ENTRIES, PolicyReceiptField.REASON_CODES)
            }
            return unique
        }

        private fun keys(keys: Collection<String>, field: PolicyReceiptField) {
            if (keys.size > MAX_ENTRIES) throw PolicyReceiptException(PolicyReceiptReason.TOO_MANY_ENTRIES, field)
            if (!keys.all(ContractGrammar.RECEIPT_KEY::matches)) {
                throw PolicyReceiptException(PolicyReceiptReason.KEY_INVALID, field)
            }
        }

        private fun stringMap(
            values: Map<String, String>,
            field: PolicyReceiptField,
            grammar: ContractGrammar,
            reason: PolicyReceiptReason,
        ) {
            keys(values.keys, field)
            if (!values.values.all(grammar::matches)) throw PolicyReceiptException(reason, field)
        }

        private fun <V : Any> parsedMap(
            entries: StrictJson.Obj,
            field: PolicyReceiptField,
            read: (StrictJson) -> V?,
        ): Map<String, V> {
            keys(entries.members.keys, field)
            val result = TreeMap<String, V>()
            for ((key, value) in entries.members) {
                result[key] = read(value) ?: throw PolicyReceiptException(valueReason(field), field)
            }
            return result
        }

        private fun parsedStrings(
            maps: Map<PolicyReceiptField, StrictJson.Obj>,
            field: PolicyReceiptField,
            grammar: ContractGrammar,
        ): Map<String, String> = parsedMap(maps.getValue(field), field) { value ->
            value.stringValue?.takeIf(grammar::matches)
        }

        private fun valueReason(field: PolicyReceiptField): PolicyReceiptReason = when (field) {
            PolicyReceiptField.COUNTS -> PolicyReceiptReason.COUNT_INVALID
            PolicyReceiptField.COUNT_BANDS -> PolicyReceiptReason.BAND_INVALID
            PolicyReceiptField.DIGESTS -> PolicyReceiptReason.DIGEST_INVALID
            PolicyReceiptField.LABELS -> PolicyReceiptReason.LABEL_INVALID
            else -> PolicyReceiptReason.FLAG_INVALID
        }

        /** Python's `EvidenceRef.sort_key` order without duplicates: type, kind, digest, JSON. */
        private fun canonicalEvidence(refs: List<EvidenceRef>): List<EvidenceRef> {
            val unique = LinkedHashMap<String, EvidenceRef>()
            for (ref in refs) unique[ref.canonicalJson()] = ref
            if (unique.size > MAX_ENTRIES) {
                throw PolicyReceiptException(PolicyReceiptReason.TOO_MANY_ENTRIES, PolicyReceiptField.EVIDENCE)
            }
            return unique.entries
                .sortedWith(
                    compareBy<Map.Entry<String, EvidenceRef>>(
                        { it.value.evidenceType },
                        { it.value.kind.wireName },
                        { it.value.digest },
                        { it.key },
                    ),
                )
                .map { it.value }
        }

        private fun <V> sorted(values: Map<String, V>): Map<String, V> = Collections.unmodifiableMap(TreeMap(values))

        internal fun hmac(key: ByteArray, message: ByteArray): ByteArray {
            val mac = Mac.getInstance("HmacSHA256")
            mac.init(SecretKeySpec(key, "HmacSHA256"))
            return mac.doFinal(message)
        }

        /** Constant-time comparison of two hex MACs. */
        internal fun sameMac(expected: String, actual: String): Boolean =
            MessageDigest.isEqual(expected.toByteArray(Charsets.US_ASCII), actual.toByteArray(Charsets.US_ASCII))
    }
}
