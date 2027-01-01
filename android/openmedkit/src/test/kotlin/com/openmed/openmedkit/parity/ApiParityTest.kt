package com.openmed.openmedkit.parity

import com.openmed.openmedkit.EntityPrediction
import com.openmed.openmedkit.OpenMed
import com.openmed.openmedkit.OpenMedModelStore
import com.openmed.openmedkit.artifact.ArtifactCacheState
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ApiParityTest {
    @Test
    fun openMedExposesSwiftParityMethods() {
        val methods = OpenMed::class.java.methods.map { it.name }.toSet()

        assertTrue(methods.contains("analyzeText"))
        assertTrue(methods.contains("extractPII"))
        assertTrue(methods.contains("extractPIIChunked"))
    }

    @Test
    fun entityPredictionExposesSwiftParityFields() {
        val fields = EntityPrediction::class.java.declaredFields.map { it.name }.toSet()

        assertTrue(fields.contains("label"))
        assertTrue(fields.contains("text"))
        assertTrue(fields.contains("confidence"))
        assertTrue(fields.contains("start"))
        assertTrue(fields.contains("end"))
    }

    @Test
    fun modelStoreExposesTheFormatAwareAcquisitionApi() {
        val methods = OpenMedModelStore::class.java.methods.map { it.name }.toSet()

        assertTrue(methods.contains("acquireArtifact"))
        assertTrue(methods.contains("cachedArtifact"))
        assertTrue(methods.contains("artifactCacheState"))
        assertEquals(
            setOf("MISSING", "PARTIAL", "READY"),
            ArtifactCacheState.entries.map { it.name }.toSet(),
        )
    }

    @Test
    fun theMlxNamedModelStoreIsGone() {
        val members = OpenMedModelStore::class.java.declaredMethods.map { it.name } +
            OpenMedModelStore::class.java.declaredFields.map { it.name }

        assertTrue(members.none { it.contains("mlx", ignoreCase = true) })
        val removedClass = runCatching { Class.forName("com.openmed.openmedkit.OpenMedMLXModelCacheState") }
        assertTrue(removedClass.exceptionOrNull() is ClassNotFoundException)
    }

    /**
     * No public Kotlin declaration in `openmedkit` is MLX-named. The only
     * public `MLX` tokens are the `ArtifactFormat.MLX` and `ArtifactRuntime.MLX`
     * wire values, which name Apple-only artifacts so that acquisition can
     * refuse them as `format_not_android_runnable`.
     */
    @Test
    fun noPublicDeclarationIsMlxNamed() {
        val moduleDirectory = requireNotNull(System.getProperty("openmedkit.moduleDirectory")) {
            "openmedkit.moduleDirectory test property is missing"
        }
        val dump = File(moduleDirectory, "api/openmedkit.api").readLines()
        assertTrue(dump.any { it.startsWith("public final class com/openmed/openmedkit/OpenMedModelStore") })

        val mlxLines = dump.map { it.trim() }.filter { it.contains("mlx", ignoreCase = true) }

        assertEquals(
            listOf(
                "public static final field MLX Lcom/openmed/openmedkit/artifact/ArtifactFormat;",
                "public static final field MLX Lcom/openmed/openmedkit/artifact/ArtifactRuntime;",
            ),
            mlxLines,
        )
        assertFalse(dump.any { it.contains("MLXModel") })
    }
}
