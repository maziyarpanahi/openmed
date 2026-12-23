package com.openmed.openmedkit.parity

import com.openmed.openmedkit.DeidentifyEngine
import com.openmed.openmedkit.EntityPrediction
import com.openmed.openmedkit.OpenMedSpan
import com.openmed.openmedkit.UnicodeOffsetContract
import com.openmed.openmedkit.evidence.EvidenceDecodingNote
import com.openmed.openmedkit.evidence.EvidenceRef
import com.openmed.openmedkit.evidence.EvidenceRefException
import com.openmed.openmedkit.evidence.EvidenceRefField
import com.openmed.openmedkit.evidence.EvidenceRefKind
import com.openmed.openmedkit.evidence.EvidenceRefLocation
import com.openmed.openmedkit.evidence.EvidenceRefReason
import com.openmed.openmedkit.contract.OpenMedContractCanonicalLabel
import com.openmed.openmedkit.contract.OpenMedContractException
import com.openmed.openmedkit.contract.OpenMedContractPolicyLabel
import com.openmed.openmedkit.contract.OpenMedContractSpan
import com.openmed.openmedkit.contract.OpenMedContractSpanAction
import com.openmed.openmedkit.deid.DeidentifyMethod
import com.openmed.openmedkit.policy.PolicyProfiles
import com.openmed.openmedkit.segmentation.Icu4jTextSegmentationAdapter
import com.openmed.openmedkit.segmentation.IcuTextSegmenter
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Rule
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import com.openmed.openmedkit.deid.DeidentifyEngine as SpanDeidentifyEngine
import com.openmed.openmedkit.deid.OpenMedSpan as DeidSpan

/**
 * Replays `tests/fixtures/parity/evidence_ref_v1.json`, produced by Python's
 * `EvidenceRef`, through [EvidenceRef] and the typed span evidence of
 * [OpenMedContractSpan], and checks the text locators the de-identification
 * paths attach.
 */
class EvidenceRefParityTest {
    @get:Rule
    val contractGate = ContractGateRule("evidence_ref_v1")

    private val fixture: JsonObject = Json.parseToJsonElement(contractGate.fixtureText()).jsonObject

    @Test
    fun sharedVectorsDecodeAndReencodeByteIdentically() {
        assertEquals("openmed.evidence_ref_vectors", fixture.text("schema"))
        assertEquals(1, fixture.getValue("version").jsonPrimitive.int)
        assertTrue(fixture.getValue("synthetic_only").jsonPrimitive.boolean)
        val cases = fixture.objects("valid")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "valid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val json = case.text("json")
            val ref = EvidenceRef.fromJson(json)

            assertEquals(json, ref.canonicalJson(), id)
            assertEquals(case.text("ref_digest"), ref.refDigest, id)
            assertEquals(ref, EvidenceRef.fromJson(Json.parseToJsonElement(json)), id)
            assertEquals(ref, EvidenceRef.fromJson(ref.toJson()), id)
        }
    }

    @Test
    fun invalidVectorsFailWithPythonReasonCodes() {
        val cases = fixture.objects("invalid")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "invalid/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val error = assertFailsWith<EvidenceRefException>(id) { EvidenceRef.fromJson(case.text("json")) }

            assertEquals(case.text("reason_code"), error.reason.code, id)
            assertEquals(case.optionalText("field"), error.field?.wireName, id)
            assertFalse(error.message.orEmpty().contains("SYNTHETIC-SURFACE-TEXT"), id)
        }
    }

    @Test
    fun textLocatorsMatchPythonKeyedDigests() {
        val key = testKey()
        val cases = fixture.objects("text_locators")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "text_locators/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val start = case.getValue("start").jsonPrimitive.int
            val end = case.getValue("end").jsonPrimitive.int
            val covered = UnicodeOffsetContract.substring(case.text("text"), start, end)
            val ref = EvidenceRef.textSpanCovering(
                surface = covered,
                start = start.toLong(),
                end = end.toLong(),
                key = key,
                evidenceType = case.text("evidence_type"),
                locator = case.optionalText("locator"),
            )

            val expected = case.text("expected")
            assertEquals(expected, ref.canonicalJson(), id)
            assertFalse(expected.contains(covered), id)
        }
    }

    @Test
    fun storedV4SpanPayloadsDecodeWithAnEmptyListAndANote() {
        val cases = fixture.objects("legacy_spans")
        assertTrue(cases.isNotEmpty())

        contractGate.cases(cases, { "legacy_spans/${it.text("id")}" }) { case ->
            val id = case.text("id")
            val record = case.getValue("span").jsonObject
            val span = OpenMedContractSpan.fromJson(record)

            assertEquals(emptyList(), span.evidence, id)
            assertEquals(case.text("expected_note"), span.evidenceDecodingNote?.wireName, id)
            assertEquals(record.text("doc_id"), span.docId, id)
            val encoded = span.toJson()
            assertEquals(JsonArray(emptyList()), encoded["evidence"], id)
            assertFalse("evidenceDecodingNote" in encoded, id)
            assertFalse("evidence_decoding_note" in encoded, id)
        }
    }

    @Test
    fun typedSpanEvidenceRoundTripsWithoutANote() {
        val key = "synthetic evidence test key".toByteArray(Charsets.UTF_8)
        val locator = EvidenceRef.textSpanCovering(surface = SENTINEL, start = 3, end = 35, key = key)
        val manifest = EvidenceRef.digest(
            digest = "sha256:" + "0".repeat(64),
            evidenceType = "round_manifest",
            mediaType = "application/json",
        )
        val span = OpenMedContractSpan(
            docId = "synthetic-doc",
            start = 3,
            end = 35,
            textHash = EvidenceRef.hmacTextHash(surface = SENTINEL, key = key),
            entityType = "full_name",
            canonicalLabel = OpenMedContractCanonicalLabel.FIRST_NAME,
            policyLabel = OpenMedContractPolicyLabel.DIRECT_IDENTIFIER,
            regulatoryTags = emptyList(),
            score = null,
            detector = null,
            evidence = listOf(locator, manifest),
            action = OpenMedContractSpanAction.MASK,
            replacement = "[FIRST_NAME]",
            reversibleId = null,
            section = null,
            metadata = JsonObject(emptyMap()),
        )

        val json = span.toJson().toString()
        val decoded = OpenMedContractSpan.fromJson(json)
        assertEquals(span, decoded)
        assertNull(decoded.evidenceDecodingNote)
        assertEquals(listOf(EvidenceRefKind.TEXT_SPAN, EvidenceRefKind.DIGEST), decoded.evidence.map { it.kind })
        assertEquals(EvidenceRefLocation(start = 3, end = 35), decoded.evidence.first().location)
        assertFalse(json.contains(SENTINEL))
    }

    @Test
    fun invalidTypedEvidenceFailsTheSpanWithoutEchoingIt() {
        val record = JsonObject(
            mapOf(
                "schema_version" to JsonPrimitive(1),
                "doc_id" to JsonPrimitive("synthetic-doc"),
                "start" to JsonPrimitive(0),
                "end" to JsonPrimitive(4),
                "text_hash" to JsonPrimitive("hmac-sha256:" + "a".repeat(64)),
                "entity_type" to JsonPrimitive("full_name"),
                "canonical_label" to JsonPrimitive("FIRST_NAME"),
                "policy_label" to JsonPrimitive("DIRECT_IDENTIFIER"),
                "regulatory_tags" to JsonArray(emptyList()),
                "score" to JsonNull,
                "detector" to JsonNull,
                "evidence" to JsonArray(
                    listOf(
                        JsonObject(
                            mapOf(
                                "kind" to JsonPrimitive("text_span"),
                                "evidence_type" to JsonPrimitive("text"),
                                "digest" to JsonPrimitive(SENTINEL),
                                "schema_version" to JsonPrimitive(1),
                            ),
                        ),
                    ),
                ),
                "action" to JsonPrimitive("mask"),
                "replacement" to JsonNull,
                "reversible_id" to JsonNull,
                "section" to JsonNull,
                "metadata" to JsonObject(emptyMap()),
            ),
        )

        val error = assertFailsWith<OpenMedContractException> { OpenMedContractSpan.fromJson(record) }
        assertEquals("OpenMedContractSpan.evidence: digest: digest_invalid", error.message)
        assertFalse(error.message.orEmpty().contains(SENTINEL))
    }

    @Test
    fun validationRefusesBadRangesAndLocationsOnDigests() {
        val digest = "sha256:" + "1".repeat(64)
        val empty = assertFailsWith<EvidenceRefException> { EvidenceRef.textSpan(digest = digest, start = 4, end = 4) }
        assertEquals(EvidenceRefReason.LOCATION_INVALID to EvidenceRefField.LOCATION, empty.reason to empty.field)
        val located = assertFailsWith<EvidenceRefException> {
            EvidenceRef.create(
                kind = EvidenceRefKind.DIGEST,
                evidenceType = "text",
                digest = digest,
                location = EvidenceRefLocation(start = 0, end = 1),
            )
        }
        assertEquals(EvidenceRefReason.LOCATION_NOT_ALLOWED, located.reason)
        val path = assertFailsWith<EvidenceRefException> {
            EvidenceRef.digest(digest = digest, evidenceType = "text", locator = "/synthetic/path")
        }
        assertEquals(EvidenceRefReason.LOCATOR_INVALID to EvidenceRefField.LOCATOR, path.reason to path.field)
        assertEquals("locator: locator_invalid", path.message)
    }

    @Test
    fun kitSpansCarryOneTextLocatorEach() {
        val prediction = EntityPrediction(label = "full_name", text = SENTINEL, confidence = 0.9f, start = 6, end = 38)
        val span = OpenMedSpan.fromEntityPrediction(prediction)

        val locator = span.evidence.single()
        assertEquals(EvidenceRefKind.TEXT_SPAN, locator.kind)
        assertEquals(EvidenceRef.TEXT_EVIDENCE_TYPE, locator.evidenceType)
        assertEquals(EvidenceRefLocation(start = 6, end = 38), locator.location)
        assertTrue(locator.digest.startsWith("hmac-sha256:"))
        assertFalse(locator.canonicalJson().contains(SENTINEL))
        assertEquals(span, OpenMedSpan.fromEntityPrediction(prediction))
        val empty = EntityPrediction(label = "full_name", text = "", confidence = 0.9f, start = 4, end = 4)
        assertEquals(emptyList(), OpenMedSpan.fromEntityPrediction(empty).evidence)
    }

    @Test
    fun policyActionsCarryOneTextLocatorEach() {
        val text = "Patient $SENTINEL was seen."
        val engine = DeidentifyEngine(segmenter = IcuTextSegmenter(adapter = Icu4jTextSegmentationAdapter()))
        val result = engine.deidentify(
            text = text,
            entities = listOf(
                EntityPrediction(label = "full_name", text = SENTINEL, confidence = 0.99f, start = 8, end = 40),
            ),
            policy = PolicyProfiles.load(),
        )

        assertTrue(result.actions.isNotEmpty())
        for (action in result.actions) {
            val locator = action.evidence.single()
            assertEquals(EvidenceRefLocation(start = action.start.toLong(), end = action.end.toLong()), locator.location)
            assertFalse(locator.canonicalJson().contains(SENTINEL))
        }
    }

    @Test
    fun appliedSpansCarryScalarOffsetLocators() {
        // The emoji is two UTF-16 units, so engine offsets and scalar offsets differ.
        val text = "😀 $SENTINEL here."
        val start = text.indexOf(SENTINEL)
        val result = SpanDeidentifyEngine().deidentify(
            text = text,
            spans = listOf(DeidSpan(start = start, end = start + SENTINEL.length, canonicalLabel = "name")),
            method = DeidentifyMethod.MASK,
        )

        val locator = result.appliedSpans.single().evidence.single()
        val scalarStart = UnicodeOffsetContract.utf16ToScalarOffset(text, start).toLong()
        assertEquals(EvidenceRefLocation(start = scalarStart, end = scalarStart + SENTINEL.length), locator.location)
        assertNotEquals(start.toLong(), scalarStart)
        assertFalse(locator.canonicalJson().contains(SENTINEL))
    }

    @Test
    fun processLocatorsAreStableWithinAProcess() {
        val first = EvidenceRef.processTextLocator(SENTINEL, 0, 7)
        assertEquals(first, EvidenceRef.processTextLocator(SENTINEL, 0, 7))
        assertNull(EvidenceRef.processTextLocator(SENTINEL, 3, 3))
        assertNull(EvidenceRef.processTextLocator(SENTINEL, 0, 999))
        assertEquals("EvidenceRef(text_span, text [0, 7))", first.toString())
        assertEquals(EvidenceDecodingNote.LEGACY_MAPPING, EvidenceDecodingNote.entries.single())
    }

    private fun testKey(): ByteArray {
        val key = fixture.objects("test_keys").first()
        assertTrue(key.getValue("test_only").jsonPrimitive.boolean)
        assertEquals("utf-8", key.text("encoding"))
        return key.text("material").toByteArray(Charsets.UTF_8)
    }

    private fun JsonObject.objects(key: String): List<JsonObject> = getValue(key).jsonArray.map { it.jsonObject }

    private fun JsonObject.text(key: String): String = getValue(key).jsonPrimitive.content

    private fun JsonObject.optionalText(key: String): String? =
        this[key]?.takeUnless { it is JsonNull }?.jsonPrimitive?.content

    private companion object {
        /** Synthetic planted material: it must never reach a description or a locator. */
        const val SENTINEL = "Quorble Zyxwick MRN-PLANTED-0042"
    }
}
