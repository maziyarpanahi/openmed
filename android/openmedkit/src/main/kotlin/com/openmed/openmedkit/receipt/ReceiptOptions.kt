package com.openmed.openmedkit.receipt

import com.openmed.openmedkit.evidence.ContractGrammar
import com.openmed.openmedkit.evidence.EvidenceRef
import com.openmed.openmedkit.policy.PolicyProfile
import com.openmed.openmedkit.policy.PolicyProfiles
import java.util.Locale

/**
 * How the Android kit builds the receipt of each de-identification result.
 *
 * Without a key ([UNSIGNED]) every result still carries a receipt, with
 * `"signature": null` and no content digests. With a key, the receipt also
 * records keyed `input_text` and `output_text` digests and is signed with
 * HMAC-SHA256, so it verifies with [ReceiptVerifier.verifyPolicyReceipt] and
 * with Python's `verify_policy_receipt`. The kit ships no key; the caller keeps
 * custody of it, and the options keep their own copy of the key bytes.
 *
 * Model and bundle details come from the caller, for example from the model
 * catalog, and are stored value-free: a hub-style model id becomes a lowercase
 * label (`org/name` becomes `org:name`), and a path-like or malformed id
 * becomes `local`. A malformed model format or revision is dropped. Nothing
 * here reads a clock: [issuedAt] is caller-supplied.
 *
 * @param key Receipt signing key, or `null` for unsigned receipts.
 * @param keyId Non-secret key identifier (default [DEFAULT_KEY_ID]).
 * @param modelId Model identifier; stored only as a value-free label.
 * @param modelFormat Model format label such as `onnx`.
 * @param modelRevision Model commit, 7 to 64 lowercase hex digits.
 * @param modelDigest `sha256:` digest of the model artifact.
 * @param bundleDigest `sha256:` digest of the model bundle.
 * @param issuedAt `YYYY-MM-DDTHH:MM:SSZ` issue time.
 * @throws PolicyReceiptException `signing_key_missing` for an empty key,
 *   `key_id_invalid`, `digest_invalid` or `timestamp_invalid`; never the value.
 */
class ReceiptOptions(
    key: ByteArray? = null,
    val keyId: String = DEFAULT_KEY_ID,
    modelId: String? = null,
    modelFormat: String? = null,
    modelRevision: String? = null,
    val modelDigest: String? = null,
    val bundleDigest: String? = null,
    val issuedAt: String? = null,
) {
    private val key: ByteArray? = key?.copyOf()

    /** The value-free `model.id` label, or `null`. */
    val modelLabel: String? = modelLabel(modelId)

    /** The `model.format` label, or `null`. */
    val modelFormat: String? = modelFormat?.takeIf(ContractGrammar.LABEL::matches)

    /** The `model.revision` label, or `null`. */
    val modelRevision: String? = modelRevision?.takeIf(ContractGrammar.REVISION::matches)

    init {
        if (key != null && key.isEmpty()) throw PolicyReceiptException(PolicyReceiptReason.SIGNING_KEY_MISSING)
        PolicyReceipt.require(
            ContractGrammar.KEY_ID,
            keyId,
            PolicyReceiptField.SIGNATURE_KEY_ID,
            PolicyReceiptReason.KEY_ID_INVALID,
        )
        for (digest in listOfNotNull(modelDigest, bundleDigest)) {
            PolicyReceipt.require(
                ContractGrammar.DIGEST,
                digest,
                PolicyReceiptField.DIGESTS,
                PolicyReceiptReason.DIGEST_INVALID,
            )
        }
        issuedAt?.let {
            PolicyReceipt.require(
                ContractGrammar.TIMESTAMP,
                it,
                PolicyReceiptField.ISSUED_AT,
                PolicyReceiptReason.TIMESTAMP_INVALID,
            )
        }
    }

    /** Whether receipts are signed. */
    val isSigning: Boolean get() = key != null

    internal fun signingKey(): ByteArray? = key

    /** Signing state and key id only; never the key or model details. */
    override fun toString(): String = "ReceiptOptions(${if (isSigning) "signed" else "unsigned"}, keyId: $keyId)"

    companion object {
        /** The key id recorded when the caller names none. */
        const val DEFAULT_KEY_ID: String = "default"

        /** Unsigned receipts with no model details. */
        @JvmField
        val UNSIGNED: ReceiptOptions = ReceiptOptions()

        /** The value-free `model.id` label for a model identifier. */
        internal fun modelLabel(modelId: String?): String? {
            if (modelId.isNullOrEmpty()) return null
            if (!ContractGrammar.HUB_MODEL_ID.matches(modelId) || ".." in modelId) return "local"
            val label = modelId.lowercase(Locale.ROOT).replace('/', ':')
            return if (ContractGrammar.LABEL.matches(label)) label else "local"
        }
    }
}

/**
 * Builds the receipt of one de-identification result.
 *
 * The profile is pinned by `tests/fixtures/parity/deidentification_receipt_v1.json`.
 */
internal object DeidentificationReceipts {
    private const val COMPLETED = "completed"
    private val CONTENT_DIGEST_CONTEXT = "openmed.policy_receipt.content_digest.v1".toByteArray(Charsets.UTF_8)
    private val KEY_SEGMENT = Regex("[A-Za-z0-9_]{1,64}")

    /** One applied span: its portable canonical label and its action. */
    data class Span(val canonicalLabel: String, val action: String)

    /**
     * Counts by portable canonical label (`entities.unmapped` for any other
     * label) and by action (`actions.other` for a non-token action),
     * `mapping_returned = false`, the method label for method results, model
     * details and artifact digests from [options], and keyed content digests
     * only when [options] has a key. No text, replacement or identifier is
     * stored.
     */
    fun build(
        originalText: String,
        deidentifiedText: String,
        spans: List<Span>,
        method: String?,
        policy: ReceiptPolicy?,
        options: ReceiptOptions,
    ): PolicyReceipt {
        val taxonomy = PolicyProfiles.bundledTaxonomyLabels().toSet()
        val counts = linkedMapOf("entities" to spans.size.toLong())
        for (span in spans) {
            val label = span.canonicalLabel.takeIf { it in taxonomy && KEY_SEGMENT.matches(it) } ?: "unmapped"
            counts.merge("entities.$label", 1L, Long::plus)
            val action = span.action.takeIf(ContractGrammar.TOKEN::matches) ?: "other"
            counts.merge("actions.$action", 1L, Long::plus)
        }
        val labels = linkedMapOf<String, String>()
        method?.takeIf(ContractGrammar.LABEL::matches)?.let { labels["method"] = it }
        options.modelLabel?.let { labels["model.id"] = it }
        options.modelFormat?.let { labels["model.format"] = it }
        options.modelRevision?.let { labels["model.revision"] = it }
        val digests = linkedMapOf<String, String>()
        options.modelDigest?.let { digests["model"] = it }
        options.bundleDigest?.let { digests["bundle"] = it }
        val key = options.signingKey()
        if (key != null) {
            digests["input_text"] = contentDigest(key, "input_text", originalText)
            digests["output_text"] = contentDigest(key, "output_text", deidentifiedText)
        }
        val receipt = PolicyReceipt.unchecked(
            receiptType = PolicyReceipt.DEIDENTIFICATION_RECEIPT_TYPE,
            decision = COMPLETED,
            sourceSchema = PolicyReceipt.DEIDENTIFICATION_SOURCE_SCHEMA,
            policy = policy,
            reasonCodes = emptyList(),
            counts = counts,
            countBands = emptyMap(),
            digests = digests,
            labels = labels,
            flags = mapOf("mapping_returned" to false),
            evidence = emptyList(),
            issuedAt = options.issuedAt,
        )
        return if (key == null) receipt else receipt.signedUnchecked(key, options.keyId)
    }

    /** The receipt `policy` member for a portable profile: name, document schema version and digest. */
    fun policy(profile: PolicyProfile): ReceiptPolicy =
        policy(name = profile.name, version = profile.schemaVersion.toString(), digest = profile.digest)

    /** A receipt `policy` member from loose parts; malformed parts are dropped, a malformed name becomes `custom`. */
    fun policy(name: String, version: String?, digest: String?): ReceiptPolicy = ReceiptPolicy(
        policyId = name.takeIf(ContractGrammar.SCHEMA_ID::matches) ?: "custom",
        version = version?.takeIf(ContractGrammar.VERSION::matches),
        digest = digest?.takeIf(ContractGrammar.DIGEST::matches),
    )

    /**
     * The keyed digest a signed receipt records for [content]: HMAC-SHA256 of
     * the UTF-8 text under `HMAC-SHA256(key, context + 0x00 + name)`, as
     * Python's `receipt_content_digest`.
     */
    fun contentDigest(key: ByteArray, name: String, content: String): String {
        val derived = PolicyReceipt.hmac(
            key,
            CONTENT_DIGEST_CONTEXT + byteArrayOf(0) + name.toByteArray(Charsets.UTF_8),
        )
        return "hmac-sha256:" + EvidenceRef.hex(PolicyReceipt.hmac(derived, content.toByteArray(Charsets.UTF_8)))
    }
}
