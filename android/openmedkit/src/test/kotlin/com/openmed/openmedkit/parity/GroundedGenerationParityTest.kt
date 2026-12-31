package com.openmed.openmedkit.parity

import com.openmed.openmedkit.UnicodeOffsetContract
import com.openmed.openmedkit.generative.GroundedAbstention
import com.openmed.openmedkit.generative.GroundedBox
import com.openmed.openmedkit.generative.GroundedClaim
import com.openmed.openmedkit.generative.GroundedEvidence
import com.openmed.openmedkit.generative.GroundedGeneration
import com.openmed.openmedkit.generative.GroundedGenerationError
import com.openmed.openmedkit.generative.GroundedGenerationException
import com.openmed.openmedkit.generative.GroundingSource
import com.openmed.openmedkit.safety.OpenMedDisclaimer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import org.junit.Rule
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.test.fail

/**
 * Replays `tests/fixtures/parity/grounded_generation_v1.json`, generated from
 * Python `openmed.clinical.grounded_generation`, through [GroundedGeneration].
 *
 * Valid envelopes must parse, expose the recorded fields and re-encode the
 * recorded canonical JSON byte for byte; invalid envelopes must fail with the
 * recorded Python reason code; text spans must resolve to the recorded
 * Unicode scalar, UTF-16 and UTF-8 offsets. Every value is synthetic.
 */
class GroundedGenerationParityTest {
    @get:Rule
    val contractGate = ContractGateRule("grounded_generation_v1")

    private val fixture: JsonObject = Json.parseToJsonElement(contractGate.fixtureText()).jsonObject
    private val valid = fixture.group("valid")
    private val invalid = fixture.group("invalid")
    private val spanBuilds = fixture.group("span_builds")

    @Test
    fun fixtureVocabulariesMatchTheKit() {
        assertEquals("openmed.grounded_generation_vectors", fixture.text("schema"))
        assertEquals(1, fixture.getValue("version").jsonPrimitive.int)
        assertTrue(fixture.getValue("synthetic_only").jsonPrimitive.boolean)
        assertEquals("unicode_scalar", fixture.text("offset_unit"))
        val pythonCodes = fixture.strings("error_codes").toSet()
        val kitCodes = GroundedGenerationError.entries.map { it.code }.toSet()
        assertTrue(pythonCodes.containsAll(kitCodes), "every kit code is a Python reason code")
        assertTrue(kitCodes.containsAll(invalid.map { it.text("code") }), "every parse code has a kit case")
        assertEquals(fixture.strings("withheld_reasons"), GroundedGeneration.WithheldReason.entries.map { it.wireName })
        assertEquals(fixture.strings("support_states"), GroundedClaim.Support.entries.map { it.wireName })
        assertEquals(fixture.strings("verification_modes"), GroundedGeneration.Verification.entries.map { it.wireName })
        assertEquals(GroundedGeneration.SCHEMA_VERSION, fixture.getValue("envelope_schema_version").jsonPrimitive.int)
        val limits = fixture.getValue("limits").jsonObject
        assertEquals(GroundedGeneration.MAX_CLAIMS, limits.getValue("max_claims").jsonPrimitive.int)
        assertEquals(
            GroundedGeneration.MAX_EVIDENCE_PER_CLAIM,
            limits.getValue("max_evidence_per_claim").jsonPrimitive.int,
        )
        assertEquals(GroundedGeneration.MAX_SAFE_INTEGER, limits.getValue("max_safe_integer").jsonPrimitive.long)
        assertTrue(valid.size >= 10 && invalid.size >= 60 && spanBuilds.size >= 10)
    }

    @Test
    fun everyValidVectorParsesAndReencodesTheCanonicalJson() {
        contractGate.cases(valid, { "valid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val envelope = GroundedGeneration.fromJson(case.text("input_json"))
            assertEquals(case.text("canonical_json"), envelope.toJson(), id)
            assertEquals(case.text("envelope_digest"), envelope.envelopeDigest, id)
            assertEquals(envelope, GroundedGeneration.fromJson(case.text("canonical_json").toByteArray()), id)

            val expected = case.getValue("expected").jsonObject
            assertEquals(expected.text("capability"), envelope.capability, id)
            assertEquals(expected.text("regulatory_tier"), envelope.regulatoryTier, id)
            assertEquals(expected.text("verification"), envelope.verification.wireName, id)
            assertEquals(expected.text("notice_id"), envelope.notice.id, id)
            assertEquals(expected.text("source_kind"), envelope.source.kind.wireName, id)
            assertEquals(expected.optionalLong("source_length"), envelope.source.length, id)
            assertEquals(expected.getValue("released").jsonPrimitive.boolean, envelope.released, id)
            assertEquals(expected.getValue("withheld_total").jsonPrimitive.long, envelope.withheldTotal, id)
            assertTrue(envelope.reviewRequired, id)
            assertEquals(
                expected.getValue("withheld").jsonObject.mapValues { it.value.jsonPrimitive.long },
                envelope.withheld.mapKeys { it.key.wireName },
                id,
            )
            val abstention = expected["abstention"]?.takeUnless { it is JsonNull }?.jsonObject
            assertEquals(abstention?.text("stage"), envelope.abstention?.stage, id)
            assertEquals(abstention?.text("reason"), envelope.abstention?.reason, id)
            assertEquals(abstention?.getValue("schema_version")?.jsonPrimitive?.int, envelope.abstention?.schemaVersion, id)

            val claims = expected.group("claims")
            assertEquals(expected.getValue("claim_count").jsonPrimitive.int, envelope.claims.size, id)
            assertEquals(claims.size, envelope.claims.size, id)
            for ((claim, row) in envelope.claims.zip(claims)) {
                assertNull(claim.text, id)
                assertEquals(row.text("claim_digest"), claim.claimDigest, id)
                assertEquals(row.text("support"), claim.support.wireName, id)
                assertEquals(row.optionalText("claim_class"), claim.claimClass, id)
                val references = row.group("evidence")
                assertEquals(references.size, claim.evidence.size, id)
                for ((reference, ref) in claim.evidence.zip(references)) {
                    assertEquals(ref.text("kind"), reference.kind.wireName, id)
                    val box = ref["box"]?.jsonArray?.map { it.jsonPrimitive.int }
                    if (box != null) {
                        assertEquals(box, reference.box?.let { listOf(it.x0, it.y0, it.x1, it.y1) }, id)
                        assertNull(reference.start, id)
                    } else {
                        assertEquals(ref.optionalLong("start"), reference.start, id)
                        assertEquals(ref.optionalLong("end"), reference.end, id)
                        assertNull(reference.box, id)
                    }
                }
            }
        }
    }

    @Test
    fun recordedOffsetsResolveThroughTheUnicodeOffsetContract() {
        contractGate.cases(valid, { "valid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val text = case.optionalText("source_text") ?: return@cases
            val envelope = GroundedGeneration.fromJson(case.text("input_json"))
            assertEquals(GroundingSource.text(text), envelope.source, id)
            val rows = case.getValue("expected").jsonObject.group("claims")
            for ((claim, row) in envelope.claims.zip(rows)) {
                for ((reference, ref) in claim.evidence.zip(row.group("evidence"))) {
                    assertEquals(ref.text("text"), reference.coveredText(text), id)
                    val utf16 = reference.utf16Span(text)
                    assertEquals(ref.getValue("utf16_start").jsonPrimitive.int, utf16.start, id)
                    assertEquals(ref.getValue("utf16_end").jsonPrimitive.int, utf16.end, id)
                    assertEquals(ref.text("text"), text.substring(utf16.start, utf16.end), id)
                    val start = reference.start!!.toInt()
                    val end = reference.end!!.toInt()
                    assertEquals(ref.getValue("utf8_start").jsonPrimitive.int, UnicodeOffsetContract.scalarToUtf8Offset(text, start), id)
                    assertEquals(ref.getValue("utf8_end").jsonPrimitive.int, UnicodeOffsetContract.scalarToUtf8Offset(text, end), id)
                }
            }
        }
    }

    @Test
    fun buildBlocksRebuildTheSameEnvelopeOnDevice() {
        var built = 0
        contractGate.cases(valid, { "valid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val spec = case["build"]?.takeUnless { it is JsonNull }?.jsonObject ?: return@cases
            val envelope = build(spec)
            val rendered = envelope.toJson()
            assertEquals(case.text("canonical_json"), rendered, id)
            val texts = spec.group("claims").map { it.text("text") }
            assertEquals(texts, envelope.claims.map { it.text }, id)
            for ((claim, text) in envelope.claims.zip(texts)) {
                assertFalse(text in rendered, id)
                assertFalse(text in claim.toString(), id)
                assertFalse(text in envelope.toString(), id)
            }
            built++
        }
        assertTrue(built >= 8)
    }

    @Test
    fun everyInvalidVectorFailsWithTheRecordedPythonCode() {
        contractGate.cases(invalid, { "invalid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val input = case.text("input_json")
            assertEquals(case.text("code"), codeOf { GroundedGeneration.fromJson(input) }, id)
            assertEquals(case.text("code"), codeOf { GroundedGeneration.fromJson(input.toByteArray()) }, id)
        }
    }

    @Test
    fun offsetsBeyondTheDeclaredSourceLengthAreRejected() {
        val case = valid.first { it.text("id") == "text-two-claims-unverified" }
        val envelope = GroundedGeneration.fromJson(case.text("input_json"))
        val length = envelope.source.length!!
        val end = envelope.claims[0].evidence[0].end!!
        fun withEnd(value: Long) = case.text("canonical_json")
            .replace("\"location\":{\"end\":$end,", "\"location\":{\"end\":$value,")
        GroundedGeneration.fromJson(withEnd(length))
        for (value in listOf(length + 1, length + 1_000, GroundedGeneration.MAX_SAFE_INTEGER)) {
            assertEquals("reference_out_of_bounds", codeOf { GroundedGeneration.fromJson(withEnd(value)) }, "$value")
        }
    }

    @Test
    fun spanBuildsMatchTheRecordedReferences() {
        contractGate.cases(spanBuilds, { "span_builds/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val text = case.text("source_text")
            val start = case.getValue("start").jsonPrimitive.long
            val end = case.getValue("end").jsonPrimitive.long
            val code = case.optionalText("code")
            if (code != null) {
                assertEquals(code, codeOf { GroundedEvidence.textSpan(text, start, end) }, id)
                return@cases
            }
            val expected = case.getValue("expected").jsonObject
            val evidence = GroundedEvidence.textSpan(text, start, end)
            assertEquals(expected.text("digest"), evidence.digest, id)
            assertEquals(expected.text("locator"), evidence.locator, id)
            assertEquals(expected.text("source_digest"), GroundingSource.text(text).digest, id)
            assertEquals(expected.getValue("source_length").jsonPrimitive.long, GroundingSource.text(text).length, id)
            assertEquals(expected.text("text"), evidence.coveredText(text), id)
            val utf16 = evidence.utf16Span(text)
            assertEquals(expected.getValue("utf16_start").jsonPrimitive.int, utf16.start, id)
            assertEquals(expected.getValue("utf16_end").jsonPrimitive.int, utf16.end, id)
            assertEquals(
                expected.getValue("utf8_start").jsonPrimitive.int,
                UnicodeOffsetContract.scalarToUtf8Offset(text, start.toInt()),
                id,
            )
            assertEquals(
                expected.getValue("utf8_end").jsonPrimitive.int,
                UnicodeOffsetContract.scalarToUtf8Offset(text, end.toInt()),
                id,
            )
            val envelope = GroundedGeneration(
                capability = "brief",
                regulatoryTier = "assistive_review",
                source = GroundingSource.text(text),
                claims = listOf(GroundedClaim(text = "Synthetic claim.", evidence = listOf(evidence))),
            )
            assertTrue("\"ref\":${expected.text("ref_json")}" in envelope.toJson(), id)
        }
    }

    @Test
    fun offsetHelpersRefuseUtf16LengthsAndForeignSources() {
        val text = "\uD83D\uDE42\uD83D\uDE42"
        assertEquals(4, text.length)
        assertEquals("reference_out_of_bounds", codeOf { GroundedEvidence.textSpan(text, 0, 3) })
        val evidence = GroundedEvidence.textSpan(text, 1, 2)
        assertEquals(2, evidence.utf16Span(text).start)
        assertEquals(4, evidence.utf16Span(text).end)
        assertEquals("\uD83D\uDE42", evidence.coveredText(text))
        assertEquals("reference_mismatch", codeOf { evidence.coveredText("\uD83D\uDE42\uD83D\uDE43") })
        assertEquals("reference_mismatch", codeOf { evidence.coveredText("\uD83D\uD83D") })
        assertEquals(
            "reference_mismatch",
            codeOf { GroundedEvidence.textSpan(text, 0, 1, source = GroundingSource.text("abc")) },
        )
        val image = GroundingSource.image(digest = "a".repeat(64), width = 8, height = 8, mediaType = "image/png")
        assertEquals("sha256:" + "a".repeat(64), image.digest)
        val region = GroundedEvidence.imageRegion(image, GroundedBox(x0 = 0, y0 = 0, x1 = 8, y1 = 8))
        assertEquals("reference_kind_mismatch", codeOf { region.coveredText(text) })
        assertEquals(
            "reference_out_of_bounds",
            codeOf { GroundedEvidence.imageRegion(image, GroundedBox(x0 = 0, y0 = 0, x1 = 9, y1 = 8)) },
        )
        assertEquals(
            "evidence_invalid",
            codeOf { GroundedEvidence.imageRegion(image, GroundedBox(x0 = 4, y0 = 0, x1 = 4, y1 = 8)) },
        )
        assertEquals(
            "reference_kind_mismatch",
            codeOf { GroundedEvidence.imageRegion(GroundingSource.text(text), GroundedBox(x0 = 0, y0 = 0, x1 = 1, y1 = 1)) },
        )
        assertEquals(
            "source_invalid",
            codeOf { GroundingSource.image(digest = "A".repeat(64), width = 8, height = 8, mediaType = "image/png") },
        )
        assertEquals("source_invalid", codeOf { GroundingSource.text("lone \uD800 surrogate") })
    }

    @Test
    fun constructionEnforcesTheEnvelopeInvariants() {
        val text = "Synthetic note: denies fever."
        val source = GroundingSource.text(text)
        val evidence = GroundedEvidence.textSpan(text, 16, 28)
        val claim = GroundedClaim(text = "Fever is denied.", evidence = listOf(evidence, evidence))
        assertEquals(1, claim.evidence.size, "duplicate evidence collapses in order")
        val abstention = GroundedAbstention(stage = "post_process", reason = "insufficient_evidence")
        assertEquals(3, abstention.schemaVersion)

        assertEquals("claim_text_invalid", codeOf { GroundedClaim(text = " \u3000\n", evidence = listOf(evidence)) })
        assertEquals("claim_text_invalid", codeOf { GroundedClaim(text = "Lone \uDC00.", evidence = listOf(evidence)) })
        assertEquals("claim_unbound", codeOf { GroundedClaim(text = "Fever.", evidence = emptyList()) })
        assertEquals(
            "claim_invalid",
            codeOf { GroundedClaim(text = "Fever.", evidence = listOf(evidence), claimClass = "Bad Class") },
        )
        assertEquals("abstention_invalid", codeOf { GroundedAbstention(stage = "preflight", reason = "insufficient_evidence") })
        assertEquals("abstention_invalid", codeOf { GroundedAbstention(stage = "inference", reason = "free text") })

        fun envelope(
            capability: String = "brief",
            tier: String = "assistive_review",
            groundingSource: GroundingSource = source,
            claims: List<GroundedClaim> = listOf(claim),
            withheld: Map<GroundedGeneration.WithheldReason, Long> = emptyMap(),
            record: GroundedAbstention? = null,
            verification: GroundedGeneration.Verification = GroundedGeneration.Verification.NONE,
            notice: OpenMedDisclaimer? = null,
        ) = GroundedGeneration(
            capability = capability,
            regulatoryTier = tier,
            source = groundingSource,
            claims = claims,
            withheld = withheld,
            abstention = record,
            verification = verification,
            notice = notice,
        )
        assertEquals("regulatory_tier_invalid", codeOf { envelope(tier = "unknown") })
        assertEquals("capability_invalid", codeOf { envelope(capability = "Brief!") })
        assertEquals("abstention_required", codeOf { envelope(claims = emptyList()) })
        assertEquals("abstention_with_claims", codeOf { envelope(record = abstention) })
        assertEquals(
            "support_invalid",
            codeOf { envelope(verification = GroundedGeneration.Verification.LOCAL_NLI) },
        )
        assertEquals("reference_foreign_source", codeOf { envelope(groundingSource = GroundingSource.text("$text More.")) })
        assertEquals("notice_invalid", codeOf { envelope(notice = OpenMedDisclaimer.forTier("informational")) })
        assertEquals(
            "withheld_invalid",
            codeOf { envelope(withheld = mapOf(GroundedGeneration.WithheldReason.UNCITED to -1L)) },
        )
        assertEquals(
            "claim_limit_exceeded",
            codeOf { envelope(claims = List(GroundedGeneration.MAX_CLAIMS + 1) { claim }) },
        )

        val built = envelope(withheld = mapOf(GroundedGeneration.WithheldReason.UNCITED to 2L))
        assertTrue(built.reviewRequired)
        assertEquals(OpenMedDisclaimer.forTier("assistive_review").id, built.notice.id)
        assertEquals(GroundedGeneration.WithheldReason.entries.size, built.withheld.size)
        assertEquals(2L, built.withheldTotal)
        val parsed = GroundedGeneration.fromJson(built.toJson())
        assertEquals(built.toJson(), parsed.toJson())
        assertNull(parsed.claims[0].text)
        assertEquals(claim.claimDigest, parsed.claims[0].claimDigest)
        val abstained = envelope(claims = emptyList(), record = abstention)
        assertEquals(abstained, GroundedGeneration.fromJson(abstained.toJson()))
    }

    @Test
    fun toStringAndJsonOmitClaimText() {
        val text = "Synthetic note: denies fever."
        val evidence = GroundedEvidence.textSpan(text, 16, 28)
        val claim = GroundedClaim(text = "$SENTINEL grounded claim", evidence = listOf(evidence))
        val envelope = GroundedGeneration(
            capability = "brief",
            regulatoryTier = "assistive_review",
            source = GroundingSource.text(text),
            claims = listOf(claim),
        )
        assertEquals("$SENTINEL grounded claim", claim.text)
        val renderings = listOf(
            claim.toString(),
            envelope.toString(),
            evidence.toString(),
            envelope.source.toString(),
            envelope.toJson(),
        )
        for (rendering in renderings) {
            assertFalse(SENTINEL in rendering, rendering)
            assertFalse("denies fever" in rendering, rendering)
        }
        assertEquals("GroundedClaim(evidence=1, support=unverified)", claim.toString())
        assertEquals(
            "GroundedGeneration(claims=1, withheld=0, abstained=false, reviewRequired=true)",
            envelope.toString(),
        )
        val error = runCatching { GroundedGeneration.fromJson("{\"$SENTINEL\":1}") }.exceptionOrNull()
        assertEquals("field_unknown", error?.message)
    }

    @Test
    fun documentsPastTheKitBoundsAreRefused() {
        assertEquals(
            "record_invalid",
            codeOf { GroundedGeneration.fromJson(ByteArray(GroundedGeneration.MAX_DOCUMENT_BYTES + 1)) },
        )
        val nested = "[".repeat(80) + "]".repeat(80)
        assertEquals("record_invalid", codeOf { GroundedGeneration.fromJson("{\"extra\":$nested}") })
        for (malformed in listOf("", "{", "{\"a\":\"\\u+123\"}", "{\"a\":\"\u0001\"}", "\uFEFF{}", "{\"a\":01}", "{\"a\":-}")) {
            assertEquals("record_invalid", codeOf { GroundedGeneration.fromJson(malformed) }, malformed)
        }
        assertEquals(
            "record_invalid",
            codeOf { GroundedGeneration.fromJson(byteArrayOf(0x7B, 0xFF.toByte(), 0x7D)) },
        )
        // A well-formed object passes the JSON layer and fails on its members.
        assertEquals("field_unknown", codeOf { GroundedGeneration.fromJson("{\"a\":\"\\ud800\"}") })
    }

    private fun build(spec: JsonObject): GroundedGeneration {
        val sourceSpec = spec.getValue("source").jsonObject
        val text = sourceSpec.optionalText("text")
        val source = if (text != null) {
            GroundingSource.text(text)
        } else {
            GroundingSource.image(
                digest = sourceSpec.text("digest"),
                width = sourceSpec.getValue("width").jsonPrimitive.int,
                height = sourceSpec.getValue("height").jsonPrimitive.int,
                mediaType = sourceSpec.text("media_type"),
            )
        }
        val claims = spec.group("claims").map { row ->
            val evidence = if (text != null) {
                row.getValue("spans").jsonArray.map { span ->
                    val (start, end) = span.jsonArray.map { it.jsonPrimitive.long }
                    GroundedEvidence.textSpan(text, start, end, source = source)
                }
            } else {
                row.getValue("boxes").jsonArray.map { box ->
                    val (x0, y0, x1, y1) = box.jsonArray.map { it.jsonPrimitive.int }
                    GroundedEvidence.imageRegion(source, GroundedBox(x0 = x0, y0 = y0, x1 = x1, y1 = y1))
                }
            }
            GroundedClaim(
                text = row.text("text"),
                evidence = evidence,
                support = GroundedClaim.Support.entries.first { it.wireName == row.text("support") },
                claimClass = row.optionalText("claim_class"),
            )
        }
        val withheld = spec.getValue("withheld").jsonObject.entries.associate { (reason, count) ->
            GroundedGeneration.WithheldReason.entries.first { it.wireName == reason } to count.jsonPrimitive.long
        }
        val abstention = spec["abstention"]?.takeUnless { it is JsonNull }?.jsonObject?.let {
            GroundedAbstention(stage = it.text("stage"), reason = it.text("reason"))
        }
        return GroundedGeneration(
            capability = spec.text("capability"),
            regulatoryTier = spec.text("regulatory_tier"),
            source = source,
            claims = claims,
            withheld = withheld,
            abstention = abstention,
            verification = GroundedGeneration.Verification.entries.first { it.wireName == spec.text("verification") },
            notice = spec.optionalText("notice_id")?.let { OpenMedDisclaimer.byId(it) },
        )
    }

    private fun codeOf(block: () -> Any?): String {
        try {
            block()
        } catch (error: GroundedGenerationException) {
            assertEquals(error.error.code, error.message)
            return error.error.code
        }
        fail("expected a grounded-generation failure")
    }

    private companion object {
        const val SENTINEL = "OMKSENTINEL7Q4Z"

        fun JsonObject.text(key: String): String = getValue(key).jsonPrimitive.content

        fun JsonObject.optionalText(key: String): String? =
            get(key)?.takeUnless { it is JsonNull }?.jsonPrimitive?.content

        fun JsonObject.optionalLong(key: String): Long? = get(key)?.takeUnless { it is JsonNull }?.jsonPrimitive?.long

        fun JsonObject.group(key: String): List<JsonObject> = getValue(key).jsonArray.map(JsonElement::jsonObject)

        fun JsonObject.strings(key: String): List<String> = getValue(key).jsonArray.map { it.jsonPrimitive.content }
    }
}
