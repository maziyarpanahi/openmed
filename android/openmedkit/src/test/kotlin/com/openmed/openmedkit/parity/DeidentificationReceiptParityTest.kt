package com.openmed.openmedkit.parity

import com.openmed.openmedkit.DeidentifiedSpanAction
import com.openmed.openmedkit.DeidentifyEngine
import com.openmed.openmedkit.EntityPrediction
import com.openmed.openmedkit.PolicyDeidentificationResult
import com.openmed.openmedkit.deid.DeidentifyAction
import com.openmed.openmedkit.deid.DeidentifyMethod
import com.openmed.openmedkit.deid.DeidentifyResult
import com.openmed.openmedkit.policy.PolicyAction
import com.openmed.openmedkit.policy.PolicyDetection
import com.openmed.openmedkit.policy.PolicyEngine
import com.openmed.openmedkit.policy.PolicyProfiles
import com.openmed.openmedkit.receipt.DeidentificationReceipts
import com.openmed.openmedkit.receipt.PolicyReceipt
import com.openmed.openmedkit.receipt.PolicyReceiptException
import com.openmed.openmedkit.receipt.PolicyReceiptField
import com.openmed.openmedkit.receipt.PolicyReceiptReason
import com.openmed.openmedkit.receipt.PolicyReceiptVerificationReason
import com.openmed.openmedkit.receipt.ReceiptOptions
import com.openmed.openmedkit.receipt.ReceiptPolicy
import com.openmed.openmedkit.receipt.ReceiptVerification
import com.openmed.openmedkit.receipt.ReceiptVerifier
import com.openmed.openmedkit.segmentation.Icu4jTextSegmentationAdapter
import com.openmed.openmedkit.segmentation.IcuTextSegmenter
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Rule
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import com.openmed.openmedkit.deid.DeidentifyEngine as SpanDeidentifyEngine
import com.openmed.openmedkit.deid.OpenMedSpan as DeidSpan

/**
 * Replays `tests/fixtures/parity/deidentification_receipt_v1.json`, produced
 * with Python's `PolicyReceipt`, through the receipts the Android kit attaches
 * to de-identification results, [PolicyReceipt] parsing and
 * [ReceiptVerifier.verifyPolicyReceipt].
 */
class DeidentificationReceiptParityTest {
    @get:Rule
    val contractGate = ContractGateRule("deidentification_receipt_v1")

    private val fixture: JsonObject = Json.parseToJsonElement(contractGate.fixtureText()).jsonObject

    @Test
    fun policyResultsCarryTheSharedReceiptBytes() {
        assertEquals("openmed.deidentification_receipt_vectors", fixture.text("schema"))
        assertEquals(1, fixture.getValue("version").jsonPrimitive.int)
        assertTrue(fixture.getValue("synthetic_only").jsonPrimitive.boolean)
        val cases = fixture.objects("policy_cases")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "policy_cases/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val text = case.text("text")
            val profile = PolicyProfiles.load(case.text("profile"))
            val detections = case.objects("detections").map {
                PolicyDetection(
                    label = it.text("label"),
                    start = it.getValue("start").jsonPrimitive.int,
                    end = it.getValue("end").jsonPrimitive.int,
                    confidencePpm = it.getValue("confidence_ppm").jsonPrimitive.int,
                )
            }
            val outcome = PolicyEngine.decide(profile, text, detections)
            val result = DeidentifyEngine.policyResult(text, outcome, profile, options(case.text("options")))

            assertEquals(case.text("expected_deidentified_text"), result.redactedText, id)
            assertEquals(case.text("receipt_json"), result.receipt.canonicalJson(), id)
            assertEquals(case.text("receipt_digest"), result.receipt.receiptDigest, id)
        }
    }

    @Test
    fun methodResultsCarryTheSharedReceiptBytes() {
        val cases = fixture.objects("method_cases")
        assertTrue(cases.isNotEmpty())
        var engineVerified = 0

        contractGate.cases(cases, { "method_cases/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val original = case.text("original_text")
            val method = DeidentifyMethod.valueOf(case.text("method").uppercase())
            val options = options(case.text("options"))
            val entities = case.objects("entities")
            val expected = PolicyReceipt.fromJson(case.text("receipt_json"))

            // The builder both engine paths share reproduces the bytes from the
            // fixture's own input and output text.
            val built = DeidentificationReceipts.build(
                originalText = original,
                deidentifiedText = case.text("deidentified_text"),
                spans = entities.map {
                    DeidentificationReceipts.Span(PolicyProfiles.canonicalLabel(it.text("label")), case.text("method"))
                },
                method = case.text("method"),
                policy = null,
                options = options,
            )
            assertEquals(case.text("receipt_json"), built.canonicalJson(), id)
            assertEquals(case.text("receipt_digest"), built.receiptDigest, id)

            // The span engine attaches the same receipt for its own output text.
            val spans = entities.map {
                DeidSpan(
                    start = it.getValue("start").jsonPrimitive.int,
                    end = it.getValue("end").jsonPrimitive.int,
                    canonicalLabel = it.text("label"),
                )
            }
            val result = SpanDeidentifyEngine().withReceiptOptions(options).deidentify(original, spans, method)
            assertEquals(expected.counts, result.receipt.counts, id)
            assertEquals(expected.labels, result.receipt.labels, id)
            assertEquals(expected.flags, result.receipt.flags, id)
            assertNull(result.receipt.policy, id)
            if (result.redactedText == case.text("deidentified_text")) {
                assertEquals(case.text("receipt_json"), result.receipt.canonicalJson(), id)
                engineVerified += 1
            } else {
                assertEquals(expected.digests["input_text"], result.receipt.digests["input_text"], id)
            }
        }
        assertTrue(engineVerified > 0)
    }

    @Test
    fun sharedReceiptsParseAndReencodeByteIdentically() {
        val planted = fixture.getValue("planted_identifiers").jsonArray.map { it.jsonPrimitive.content }
        val cases = fixture.objects("policy_cases") + fixture.objects("method_cases")

        for (case in cases) {
            val id = case.text("id")
            val json = case.text("receipt_json")
            val receipt = PolicyReceipt.fromJson(json)

            assertEquals(json, receipt.canonicalJson(), id)
            assertEquals(case.text("receipt_digest"), receipt.receiptDigest, id)
            assertEquals(receipt, PolicyReceipt.fromJson(receipt.toJson().toString()), id)
            for (identifier in planted) assertFalse(json.contains(identifier), id)
        }
    }

    @Test
    fun verificationVectorsMatchPython() {
        val cases = fixture.objects("verification")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "verification/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val outcome = ReceiptVerifier.verifyPolicyReceipt(
                receiptJson = case.text("json"),
                key = key(case.text("key")),
                keyId = case.optionalText("expected_key_id"),
            )

            assertEquals(case.text("reason_code"), outcome.reason.code, id)
            assertEquals(case.getValue("valid").jsonPrimitive.boolean, outcome.isValid, id)
            assertEquals(case.optionalText("receipt_digest"), outcome.receiptDigest, id)
            assertFalse(outcome.toString().contains("hmac"), id)
        }
    }

    @Test
    fun invalidVectorsFailWithPythonReasonCodes() {
        val cases = fixture.objects("invalid")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "invalid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val error = assertFailsWith<PolicyReceiptException>(id) { PolicyReceipt.fromJson(case.text("json")) }

            assertEquals(case.text("reason_code"), error.reason.code, id)
            assertEquals(case.optionalText("field"), error.field?.wireName, id)
            assertFalse(error.message.orEmpty().contains("Quorble"), id)
        }
    }

    @Test
    fun plantedIdentifierNeverReachesASignedReceipt() {
        val planted = "Quorble Zyxwick"
        val text = "Patient $planted was seen on 2026-03-02."
        val options = ReceiptOptions(
            key = SYNTHETIC_KEY,
            keyId = "test-only",
            modelId = "OpenMed/Synthetic-PII-Test-v1",
            issuedAt = "2026-01-02T03:04:05Z",
        )
        val profile = PolicyProfiles.load(PolicyProfiles.DEFAULT_PROFILE)
        val result = policyEngine().withReceiptOptions(options).deidentify(
            text,
            listOf(
                EntityPrediction(label = "full_name", text = planted, confidence = 0.99f, start = 8, end = 23),
                EntityPrediction(label = "date", text = "2026-03-02", confidence = 0.99f, start = 32, end = 42),
            ),
            profile,
        )
        val receiptJson = result.receipt.canonicalJson()

        assertFalse(receiptJson.contains(planted))
        assertFalse(receiptJson.contains("Quorble"))
        assertFalse(receiptJson.contains("2026-03-02"))
        assertFalse(result.receipt.toString().contains("Quorble"))
        assertEquals(result.actions.size.toLong(), result.receipt.counts["entities"])
        assertEquals("openmed:synthetic-pii-test-v1", result.receipt.labels["model.id"])
        assertEquals(profile.name, result.receipt.policy?.policyId)
        assertEquals(profile.digest, result.receipt.policy?.digest)
        assertEquals(profile.schemaVersion.toString(), result.receipt.policy?.version)

        val spanResult = SpanDeidentifyEngine().withReceiptOptions(options).deidentify(
            text,
            listOf(DeidSpan(start = 8, end = 23, canonicalLabel = "full_name")),
            DeidentifyMethod.MASK,
        )
        val spanJson = spanResult.receipt.canonicalJson()
        assertFalse(spanJson.contains(planted))
        assertFalse(spanResult.receipt.toJson().toString().contains("Quorble"))
        assertEquals("mask", spanResult.receipt.labels["method"])
    }

    @Test
    fun signedReceiptsVerifyWithTheReceiptVerifier() {
        val text = "Seen on 2026-03-02."
        val result = policyEngine()
            .withReceiptOptions(ReceiptOptions(key = SYNTHETIC_KEY, keyId = "test-only"))
            .deidentify(
                text,
                listOf(EntityPrediction(label = "date", text = "2026-03-02", confidence = 0.99f, start = 8, end = 18)),
                PolicyProfiles.load(PolicyProfiles.DEFAULT_PROFILE),
            )

        val outcome = ReceiptVerifier.verifyPolicyReceipt(result.receipt.canonicalJson(), SYNTHETIC_KEY, "test-only")
        assertEquals(PolicyReceiptVerificationReason.VERIFIED, outcome.reason)
        assertEquals("test-only", outcome.keyId)
        assertEquals(result.receipt.receiptDigest, outcome.receiptDigest)
        assertEquals(PolicyReceiptVerificationReason.VERIFIED, result.receipt.verify(SYNTHETIC_KEY).reason)
        assertEquals(
            PolicyReceiptVerificationReason.SIGNATURE_MISMATCH,
            result.receipt.verify("another synthetic key".toByteArray()).reason,
        )
        assertEquals(
            PolicyReceiptVerificationReason.RECEIPT_UNSIGNED,
            result.receipt.unsigned().verify(SYNTHETIC_KEY).reason,
        )
        assertEquals(
            DeidentificationReceipts.contentDigest(SYNTHETIC_KEY, "input_text", text),
            result.receipt.digests["input_text"],
        )
        // The audit-report verifier is unchanged and still refuses a receipt.
        val audit = ReceiptVerifier.verify(result.receipt.canonicalJson(), SYNTHETIC_KEY)
        assertTrue(audit is ReceiptVerification.Rejected)
        assertFailsWith<PolicyReceiptException> {
            ReceiptVerifier.verifyPolicyReceipt(result.receipt.canonicalJson(), ByteArray(0))
        }

        val spanResult = SpanDeidentifyEngine()
            .withReceiptOptions(ReceiptOptions(key = SYNTHETIC_KEY, keyId = "test-only"))
            .deidentify(text, listOf(DeidSpan(start = 8, end = 18, canonicalLabel = "date")), DeidentifyMethod.REMOVE)
        assertEquals(
            PolicyReceiptVerificationReason.VERIFIED,
            spanResult.receipt.verify(SYNTHETIC_KEY, "test-only").reason,
        )
    }

    @Test
    fun everyResultHasAReceiptByDefault() {
        val policyResult = policyEngine().deidentify(
            "Seen on 2026-03-02.",
            listOf(EntityPrediction(label = "date", text = "2026-03-02", confidence = 0.99f, start = 8, end = 18)),
            PolicyProfiles.load(PolicyProfiles.DEFAULT_PROFILE),
        )
        assertFalse(policyResult.receipt.isSigned)
        assertNull(policyResult.receipt.digests["input_text"])
        assertEquals("deidentification", policyResult.receipt.receiptType)
        assertEquals("openmed.deidentification_result.v1", policyResult.receipt.sourceSchema)
        assertEquals(mapOf("actions.mask" to 1L, "entities" to 1L, "entities.DATE" to 1L), policyResult.receipt.counts)

        val engine = SpanDeidentifyEngine()
        val empty = engine.deidentify("Synthetic note.", emptyList(), DeidentifyMethod.MASK)
        assertEquals(mapOf("entities" to 0L), empty.receipt.counts)
        assertEquals(mapOf("method" to "mask"), empty.receipt.labels)
        val perLabel = engine.deidentify(
            "Seen on 2026-03-02.",
            listOf(DeidSpan(start = 8, end = 18, canonicalLabel = "date")),
            mapOf("date" to DeidentifyMethod.REMOVE),
        )
        assertEquals(emptyMap(), perLabel.receipt.labels)
        assertEquals(1L, perLabel.receipt.counts["actions.remove"])

        // Results built directly get an unsigned receipt counted from their actions.
        val built = PolicyDeidentificationResult(
            redactedText = "Seen on [DATE].",
            policyName = "hipaa_safe_harbor",
            actions = listOf(
                DeidentifiedSpanAction(
                    label = "date",
                    canonicalLabel = "DATE",
                    action = PolicyAction.MASK,
                    start = 8,
                    end = 18,
                    confidence = 0.99f,
                    replacement = "[DATE]",
                ),
            ),
        )
        assertEquals(ReceiptPolicy(policyId = "hipaa_safe_harbor"), built.receipt.policy)
        assertEquals(1L, built.receipt.counts["entities.DATE"])
        val direct = DeidentifyResult(
            redactedText = "Seen on .",
            actions = listOf(
                DeidentifyAction(
                    span = DeidSpan(start = 8, end = 18, canonicalLabel = "DATE"),
                    method = DeidentifyMethod.REMOVE,
                    replacement = "",
                    outputStart = 8,
                    outputEnd = 8,
                ),
            ),
        )
        assertEquals(1L, direct.receipt.counts["actions.remove"])
        assertEquals(direct, direct.copy())
    }

    @Test
    fun optionsAndConstructionRefuseBadInputsWithoutEchoingThem() {
        val planted = "Quorble-Zyxwick-0042"
        fun refusal(block: () -> Unit): PolicyReceiptException = assertFailsWith<PolicyReceiptException>(block = block)

        assertEquals(PolicyReceiptReason.SIGNING_KEY_MISSING, refusal { ReceiptOptions(key = ByteArray(0)) }.reason)
        refusal { ReceiptOptions(keyId = "-$planted") }.let {
            assertEquals(PolicyReceiptReason.KEY_ID_INVALID, it.reason)
            assertEquals(PolicyReceiptField.SIGNATURE_KEY_ID, it.field)
            assertFalse(it.message.orEmpty().contains(planted))
        }
        refusal { ReceiptOptions(modelDigest = planted) }.let {
            assertEquals(PolicyReceiptReason.DIGEST_INVALID, it.reason)
            assertEquals(PolicyReceiptField.DIGESTS, it.field)
        }
        assertEquals(
            PolicyReceiptReason.TIMESTAMP_INVALID,
            refusal { ReceiptOptions(issuedAt = "2026-01-02 03:04:05") }.reason,
        )
        assertEquals(
            PolicyReceiptField.DECISION,
            refusal { PolicyReceipt.create(receiptType = "deidentification", decision = planted) }.field,
        )
        assertEquals(
            PolicyReceiptField.POLICY_DIGEST,
            refusal { ReceiptPolicy(policyId = "x", digest = planted) }.field,
        )

        val options = ReceiptOptions(key = SYNTHETIC_KEY, modelId = "synthetic/../$planted")
        assertEquals("local", options.modelLabel)
        assertFalse(options.toString().contains(planted))
        assertFalse(options.toString().contains(String(SYNTHETIC_KEY)))
    }

    @Test
    fun publicConstructionNormalizesAndSigns() {
        val receipt = PolicyReceipt.create(
            receiptType = "deidentification",
            decision = "completed",
            reasonCodes = listOf("b_code", "a_code", "b_code"),
            counts = mapOf("entities" to 2L),
            flags = mapOf("mapping_returned" to false),
        )
        assertEquals(listOf("a_code", "b_code"), receipt.reasonCodes)
        assertFailsWith<PolicyReceiptException> { receipt.signed(ByteArray(0), "test-only") }

        val signed = receipt.signed(SYNTHETIC_KEY, "test-only")
        assertEquals(receipt.receiptDigest, signed.receiptDigest)
        assertEquals(PolicyReceiptVerificationReason.VERIFIED, signed.verify(SYNTHETIC_KEY, "test-only").reason)
        assertEquals(
            PolicyReceiptVerificationReason.SIGNATURE_KEY_MISMATCH,
            signed.verify(SYNTHETIC_KEY, "other").reason,
        )
        assertEquals(signed, PolicyReceipt.fromJson(signed.canonicalJson()))
        assertEquals("PolicyReceipt(deidentification, completed, signed)", signed.toString())
        assertEquals(JsonNull, receipt.toJson()["signature"])
        val flags = signed.toJson().getValue("flags").jsonObject
        assertEquals(false, flags["mapping_returned"]?.jsonPrimitive?.booleanOrNull)
    }

    private fun policyEngine(): DeidentifyEngine =
        DeidentifyEngine(segmenter = IcuTextSegmenter(adapter = Icu4jTextSegmentationAdapter()))

    private fun key(keyId: String): ByteArray {
        val entry = fixture.objects("test_keys").first { it.text("key_id") == keyId }
        assertTrue(entry.getValue("test_only").jsonPrimitive.boolean)
        return entry.text("material").toByteArray(Charsets.UTF_8)
    }

    private fun options(name: String): ReceiptOptions {
        val entry = fixture.objects("options").first { it.text("id") == name }
        val keyId = entry.optionalText("key_id")
        return ReceiptOptions(
            key = keyId?.let(::key),
            keyId = keyId ?: ReceiptOptions.DEFAULT_KEY_ID,
            modelId = entry.optionalText("model_id"),
            modelFormat = entry.optionalText("model_format"),
            modelRevision = entry.optionalText("model_revision"),
            modelDigest = entry.optionalText("model_digest"),
            bundleDigest = entry.optionalText("bundle_digest"),
            issuedAt = entry.optionalText("issued_at"),
        )
    }

    private fun JsonObject.objects(key: String): List<JsonObject> = getValue(key).jsonArray.map { it.jsonObject }

    private fun JsonObject.text(key: String): String = getValue(key).jsonPrimitive.content

    private fun JsonObject.optionalText(key: String): String? =
        this[key]?.takeIf { it != JsonNull }?.jsonPrimitive?.content

    private companion object {
        val SYNTHETIC_KEY: ByteArray = "synthetic receipt test key".toByteArray(Charsets.UTF_8)
    }
}
