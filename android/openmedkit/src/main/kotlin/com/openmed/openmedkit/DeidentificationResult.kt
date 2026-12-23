package com.openmed.openmedkit

import com.openmed.openmedkit.evidence.EvidenceRef
import com.openmed.openmedkit.policy.PolicyAction
import com.openmed.openmedkit.policy.PolicyDecisionResult
import com.openmed.openmedkit.policy.PolicyDetection
import com.openmed.openmedkit.policy.PolicyEngine
import com.openmed.openmedkit.policy.PolicyProfile
import com.openmed.openmedkit.receipt.DeidentificationReceipts
import com.openmed.openmedkit.receipt.PolicyReceipt
import com.openmed.openmedkit.receipt.ReceiptOptions
import com.openmed.openmedkit.segmentation.IcuTextSegmenter

/**
 * A single action applied to a detected span during policy de-identification.
 *
 * [evidence] holds value-free [EvidenceRef] locators: [DeidentifyEngine] attaches
 * one `text_span` locator for `[start, end)` whose digest is a per-process keyed
 * hash of the covered text. The text itself is never stored.
 */
data class DeidentifiedSpanAction(
    val label: String,
    val canonicalLabel: String,
    val action: PolicyAction,
    val start: Int,
    val end: Int,
    val confidence: Float,
    val replacement: String?,
    val evidence: List<EvidenceRef> = emptyList(),
)

/**
 * Result of policy-driven de-identification.
 *
 * [receipt] is the value-free [PolicyReceipt] of the run: the policy name,
 * version and digest, span counts by canonical label and action, the model
 * details of the engine's [ReceiptOptions] and, when those options carry a key,
 * keyed input and output digests and an HMAC-SHA256 signature. A result built
 * directly gets an unsigned receipt that names [policyName] only.
 */
data class PolicyDeidentificationResult(
    val redactedText: String,
    val policyName: String,
    val actions: List<DeidentifiedSpanAction>,
    val receipt: PolicyReceipt = DeidentificationReceipts.build(
        originalText = "",
        deidentifiedText = redactedText,
        spans = actions.map { DeidentificationReceipts.Span(it.canonicalLabel, it.action.wireName) },
        method = null,
        policy = DeidentificationReceipts.policy(name = policyName, version = null, digest = null),
        options = ReceiptOptions.UNSIGNED,
    ),
)

/**
 * De-identification engine driven by bundled policy profile actions.
 *
 * Input and action offsets follow the shared Unicode scalar contract. Entities
 * are first snapped to grapheme boundaries (a platform pre-step); the shared
 * portable [PolicyEngine] then applies label normalization, thresholds,
 * overlap resolution, and rendering, so the output matches every other
 * OpenMedKit surface for the same spans.
 */
class DeidentifyEngine(
    private val segmenter: IcuTextSegmenter = IcuTextSegmenter(),
) {
    /**
     * How each result's [PolicyDeidentificationResult.receipt] is built:
     * [ReceiptOptions.UNSIGNED] unless set with [withReceiptOptions].
     */
    var receiptOptions: ReceiptOptions = ReceiptOptions.UNSIGNED
        private set

    /**
     * A copy of this engine whose results carry receipts built with [options],
     * for example signed with a host-held key and naming the model in use.
     */
    fun withReceiptOptions(options: ReceiptOptions): DeidentifyEngine =
        DeidentifyEngine(segmenter).also { it.receiptOptions = options }

    fun deidentify(
        text: String,
        entities: List<EntityPrediction>,
        policy: PolicyProfile,
        surrogateKey: ByteArray? = null,
    ): PolicyDeidentificationResult {
        val length = UnicodeOffsetContract.scalarLength(text)
        val detections = entities
            .map { it.snappedToGraphemeBoundaries(text, segmenter) }
            .filter { it.start >= 0 && it.end > it.start && it.end <= length }
            .map { entity ->
                PolicyDetection(
                    label = entity.label,
                    start = entity.start,
                    end = entity.end,
                    confidencePpm = KitParity.confidencePpm(entity.confidence),
                )
            }
        val outcome = PolicyEngine.decide(policy, text, detections, surrogateKey = surrogateKey)
        return policyResult(text, outcome, policy, receiptOptions)
    }

    internal companion object {
        /** The public result of one policy engine run, with its receipt. */
        fun policyResult(
            text: String,
            outcome: PolicyDecisionResult,
            policy: PolicyProfile,
            receiptOptions: ReceiptOptions,
        ): PolicyDeidentificationResult {
            val actions = outcome.result.spans.map { span ->
                DeidentifiedSpanAction(
                    label = span.label,
                    canonicalLabel = span.canonicalLabel,
                    action = PolicyAction.fromWireName(span.action),
                    start = span.start,
                    end = span.end,
                    confidence = (span.confidencePpm ?: 0) / KitParity.CONFIDENCE_SCALE.toFloat(),
                    replacement = span.replacement,
                    evidence = listOfNotNull(EvidenceRef.processTextLocator(text, span.start, span.end)),
                )
            }
            val receipt = DeidentificationReceipts.build(
                originalText = text,
                deidentifiedText = outcome.result.deidentifiedText,
                spans = outcome.result.spans.map { DeidentificationReceipts.Span(it.canonicalLabel, it.action) },
                method = null,
                policy = DeidentificationReceipts.policy(policy),
                options = receiptOptions,
            )
            return PolicyDeidentificationResult(
                redactedText = outcome.result.deidentifiedText,
                policyName = policy.name,
                actions = actions,
                receipt = receipt,
            )
        }
    }
}
