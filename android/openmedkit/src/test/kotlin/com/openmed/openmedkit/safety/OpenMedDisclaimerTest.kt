package com.openmed.openmedkit.safety

import com.openmed.openmedkit.catalog.ModelCatalogEntry
import com.openmed.openmedkit.parity.ContractGateRule
import java.time.Instant
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test

class OpenMedDisclaimerTest {
    @get:Rule
    val contractGate = ContractGateRule("safety_primitives_v1")

    private val vectors = Json.parseToJsonElement(contractGate.fixtureText()).jsonObject

    @Test fun matchesEverySharedVector() {
        val tiers = vectors.getValue("tiers").jsonArray
        contractGate.cases(tiers, { "tiers/${it.jsonObject.getValue("tier").jsonPrimitive.content}" }) { entry ->
            val row = entry.jsonObject
            val tier = row.getValue("tier").jsonPrimitive.content
            assertEquals(row.getValue("notice_id").jsonPrimitive.content, OpenMedDisclaimer.forTier(tier).id)
            val model = ModelCatalogEntry("test", emptyList(), null, null, emptyList(), null, "test", regulatoryTier = tier)
            assertEquals(row.getValue("obligations").jsonArray.map { it.jsonPrimitive.content }.toSet(), model.regulatoryObligations)
        }
        val instant = Instant.parse(vectors.getValue("acknowledged_at").jsonPrimitive.content)
        val notices = vectors.getValue("notices").jsonArray
        contractGate.cases(notices, { "notices/${it.jsonObject.getValue("id").jsonPrimitive.content}" }) { entry ->
            val row = entry.jsonObject
            val notice = requireNotNull(OpenMedDisclaimer.byId(row.getValue("id").jsonPrimitive.content))
            assertEquals(row.getValue("version").jsonPrimitive.content, notice.version)
            assertEquals(row.getValue("version_digest").jsonPrimitive.content, notice.versionDigest)
            assertEquals(row.getValue("text").jsonPrimitive.content, notice.text)
            assertEquals(row.getValue("tier").jsonPrimitive.content, notice.tier)
            assertEquals(row.getValue("locale").jsonPrimitive.content, notice.locale)
            assertEquals(row.getValue("requires_acknowledgement").jsonPrimitive.boolean, notice.requiresAcknowledgement)
            assertEquals(!notice.requiresAcknowledgement, notice.permitsResults(null))
            val receipt = notice.acknowledge(instant)
            assertEquals(row.getValue("acknowledgement"), receipt?.toJson() ?: JsonNull)
            assertTrue(notice.permitsResults(receipt))
        }
        contractGate.cases(listOf("capability_notices", "entry_point_overrides"), { it }) { key ->
            vectors.getValue(key).jsonObject.forEach { (code, id) ->
                assertEquals(id.jsonPrimitive.content, OpenMedDisclaimer.forCapability(code)?.id)
            }
        }
    }

    @Test fun requiresTheCurrentNoticeVersionAndAValidTime() {
        val notice = OpenMedDisclaimer.forTier("future")
        assertEquals("restricted", notice.tier)
        val receipt = requireNotNull(notice.acknowledge(Instant.parse("2026-01-01T00:00:00.123456Z")))
        assertEquals("2026-01-01T00:00:00.123456+00:00", receipt.acknowledgedAt)
        assertFalse(notice.permitsResults(receipt.copy(versionDigest = "stale")))
        assertFalse(notice.permitsResults(receipt.copy(acknowledgedAt = "invalid")))
        assertFalse(notice.permitsResults(receipt.copy(acknowledgedAt = "2026-01-01T00:00:00")))
        for (instant in listOf("2026-01-01T00:00:00Z", "2026-01-01T01:00:00+01:00", "2026-01-01T00:00:00.5+00:00")) {
            assertTrue(notice.permitsResults(receipt.copy(acknowledgedAt = instant)))
        }
        assertEquals(notice.id, OpenMedDisclaimer.forCapability("future_capability")?.id)
        assertNull(OpenMedDisclaimer.byId("openmed.future"))
        assertFalse(OpenMedDisclaimer.forTier("assistive_review").permitsResults(receipt))
    }
}
