package com.openmed.openmedkit

import com.openmed.openmedkit.artifact.ArtifactAcquisitionReason
import com.openmed.openmedkit.artifact.ArtifactAcquisitionRequest
import com.openmed.openmedkit.artifact.ArtifactAcquisitionResult
import com.openmed.openmedkit.artifact.ArtifactBackendCapability
import com.openmed.openmedkit.artifact.ArtifactCacheState
import com.openmed.openmedkit.artifact.ArtifactFormat
import com.openmed.openmedkit.artifact.ArtifactNetworkConsent
import com.openmed.openmedkit.artifact.ArtifactRef
import com.openmed.openmedkit.artifact.ArtifactRuntime
import com.openmed.openmedkit.artifact.HuggingFaceFixtureServer
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class OpenMedModelStoreTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun formatAwareStoreAcquiresInsteadOfThrowing() = runBlocking<Unit> {
        val cacheDirectory = temporaryFolder.newFolder("store")
        val repoId = "OpenMed/store-synthetic-onnx"
        HuggingFaceFixtureServer(
            repoId,
            mapOf(
                "model.onnx" to HuggingFaceFixtureServer.syntheticOnnx(4096),
                "config.json" to """{"synthetic":true}""".toByteArray(),
            ),
        ).use { server ->
            val ref = ArtifactRef(
                repoId = repoId,
                format = ArtifactFormat.ONNX,
                runtime = ArtifactRuntime.ONNX_RUNTIME,
                digest = server.digest(),
                revision = HuggingFaceFixtureServer.REVISION_SHA,
            )
            val request = ArtifactAcquisitionRequest(
                ref,
                ArtifactBackendCapability.onnxRuntime(),
                ArtifactNetworkConsent.GRANTED,
            )
            assertEquals(
                ArtifactCacheState.MISSING,
                OpenMedModelStore.artifactCacheState(ref, cacheDirectory),
            )

            val result = OpenMedModelStore.acquireArtifact(request, cacheDirectory, server.client())

            assertIs<ArtifactAcquisitionResult.Downloaded>(result)
            assertEquals(
                ArtifactCacheState.READY,
                OpenMedModelStore.artifactCacheState(ref, cacheDirectory),
            )
            assertEquals(
                result.artifact.directory,
                assertNotNull(OpenMedModelStore.cachedArtifact(ref, cacheDirectory)).directory,
            )
        }
    }

    @Test
    fun appleOnlyFormatsAreRefusedWithoutTouchingTheCacheOrNetwork() = runBlocking<Unit> {
        val cacheDirectory = temporaryFolder.newFolder("apple-only")
        val repoId = "OpenMed/store-synthetic-mlx"
        HuggingFaceFixtureServer(
            repoId,
            mapOf("config.json" to """{"synthetic":true}""".toByteArray()),
        ).use { server ->
            val ref = ArtifactRef(
                repoId = repoId,
                format = ArtifactFormat.MLX,
                runtime = ArtifactRuntime.MLX,
                digest = server.digest(),
                revision = HuggingFaceFixtureServer.REVISION_SHA,
            )
            val request = ArtifactAcquisitionRequest(
                ref,
                ArtifactBackendCapability.onnxRuntime(),
                ArtifactNetworkConsent.GRANTED,
            )

            val result = OpenMedModelStore.acquireArtifact(request, cacheDirectory, server.client())

            assertIs<ArtifactAcquisitionResult.Unsupported>(result)
            assertEquals(ArtifactAcquisitionReason.FORMAT_NOT_ANDROID_RUNNABLE, result.reason)
            assertTrue(server.requests.isEmpty())
            assertEquals(
                ArtifactCacheState.MISSING,
                OpenMedModelStore.artifactCacheState(ref, cacheDirectory),
            )
            assertNull(OpenMedModelStore.cachedArtifact(ref, cacheDirectory))
        }
    }
}
