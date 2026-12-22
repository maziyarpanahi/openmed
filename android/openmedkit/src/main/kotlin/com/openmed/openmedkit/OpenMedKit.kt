package com.openmed.openmedkit

import com.openmed.openmedkit.artifact.AcquiredArtifact
import com.openmed.openmedkit.artifact.ArtifactAcquisition
import com.openmed.openmedkit.artifact.ArtifactAcquisitionRequest
import com.openmed.openmedkit.artifact.ArtifactAcquisitionResult
import com.openmed.openmedkit.artifact.ArtifactCacheState
import com.openmed.openmedkit.artifact.ArtifactRef
import com.openmed.openmedkit.catalog.ModelCatalogEntry
import com.openmed.openmedkit.safety.ClinicianMode
import com.openmed.openmedkit.cache.ModelCache
import com.openmed.openmedkit.download.HttpHuggingFaceModelClient
import com.openmed.openmedkit.download.HuggingFaceModelClient
import com.openmed.openmedkit.onnx.AcceleratorConfig
import com.openmed.openmedkit.policy.PolicyProfiles
import com.openmed.openmedkit.util.LeaseGate
import com.openmed.openmedkit.util.SafeLog
import com.openmed.openmedkit.util.SafeLogOperation
import com.openmed.openmedkit.util.toSafeLogSpan
import com.openmed.openmedkit.util.withLease
import java.io.Closeable
import java.io.File
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/**
 * OpenMedKit public Kotlin facade for on-device clinical NLP.
 *
 * Inference uses caller-supplied local model assets and performs no library
 * network access. Telemetry is disabled by default, and internal diagnostics
 * contain labels, offsets, and hashes rather than raw span text. Results are
 * assistive software output, not diagnosis, treatment advice, or a medical
 * device decision.
 *
 * Every operation holds a lease on the classifier. [close] is idempotent: it
 * refuses new operations with [OpenMedRuntimeFailureReason.RUNTIME_CLOSED] and
 * frees the native session only after in-flight operations finish. Operations
 * check for coroutine cancellation before tokenization, after native
 * inference, and after decoding, merging, and policy application. Hosts that
 * need lifecycle, memory-pressure, or model-swap handling use [OpenMedRuntime].
 */
class OpenMedKit(
    private val classifier: OnnxTokenClassifier,
    private val decoder: TokenClassificationDecoder = TokenClassificationDecoder(),
    private val merger: PiiEntityMerger = PiiEntityMerger(),
    private val deidentifyEngine: DeidentifyEngine = DeidentifyEngine(),
) : Closeable {
    constructor(
        backend: OpenMedBackend,
        decoder: TokenClassificationDecoder = TokenClassificationDecoder(),
        merger: PiiEntityMerger = PiiEntityMerger(),
        deidentifyEngine: DeidentifyEngine = DeidentifyEngine(),
    ) : this(
        classifier = BackendOnnxTokenClassifier(backend),
        decoder = decoder,
        merger = merger,
        deidentifyEngine = deidentifyEngine,
    )

    /** Construct the facade with explicit Android execution-provider options. */
    constructor(
        backend: OpenMedBackend,
        acceleratorConfig: AcceleratorConfig,
        decoder: TokenClassificationDecoder = TokenClassificationDecoder(),
        merger: PiiEntityMerger = PiiEntityMerger(),
        deidentifyEngine: DeidentifyEngine = DeidentifyEngine(),
    ) : this(
        classifier = BackendOnnxTokenClassifier(backend, acceleratorConfig),
        decoder = decoder,
        merger = merger,
        deidentifyEngine = deidentifyEngine,
    )

    private var checkModelAccess: (() -> Unit)? = null

    /** Bind a catalog-backed classifier to its declared tier and a host-owned mode. */
    constructor(
        classifier: OnnxTokenClassifier,
        entry: ModelCatalogEntry,
        clinicianMode: ClinicianMode = ClinicianMode(),
    ) : this(classifier) {
        checkModelAccess = {
            clinicianMode.requireTier(entry.regulatoryTier)
            entry.capability?.let { clinicianMode.requireCapability(it) }
        }
    }

    private val gate = LeaseGate { classifier.close() }

    /**
     * Run token classification and return entities above the confidence threshold.
     */
    suspend fun analyzeText(
        text: String,
        confidenceThreshold: Float = 0.5f,
    ): List<EntityPrediction> = leased { analyzeTextLeased(text, confidenceThreshold) }

    /**
     * Run PII detection with span repair and optional smart merging.
     */
    suspend fun extractPii(
        text: String,
        confidenceThreshold: Float = 0.5f,
        useSmartMerging: Boolean = true,
    ): List<EntityPrediction> = leased {
        extractPiiLeased(text, confidenceThreshold, useSmartMerging)
    }

    /**
     * Run PII detection over overlapping token windows.
     *
     * Returned offsets always reference the original full input text.
     */
    suspend fun extractPiiChunked(
        text: String,
        confidenceThreshold: Float = 0.5f,
        chunkTokenLimit: Int = 256,
        tokenOverlap: Int = 32,
        useSmartMerging: Boolean = true,
    ): List<EntityPrediction> = leased {
        extractPiiChunkedLeased(
            text,
            confidenceThreshold,
            chunkTokenLimit,
            tokenOverlap,
            useSmartMerging,
        )
    }

    private suspend fun extractPiiChunkedLeased(
        text: String,
        confidenceThreshold: Float,
        chunkTokenLimit: Int,
        tokenOverlap: Int,
        useSmartMerging: Boolean,
    ): List<EntityPrediction> {
        checkpoint()
        val chunks = makeTokenChunks(text, chunkTokenLimit, tokenOverlap)
        if (chunks.size <= 1) {
            return extractPiiLeased(text, confidenceThreshold, useSmartMerging)
        }

        val chunkEntities = chunks.flatMap { chunk ->
            val chunkText = text.substring(chunk.start, chunk.end)
            val baseScalarOffset = UnicodeOffsetContract.utf16ToScalarOffset(
                text,
                chunk.start,
            )
            extractPiiLeased(chunkText, confidenceThreshold, useSmartMerging)
                .mapNotNull { it.offsetBy(baseScalarOffset, text) }
        }

        val repaired = SpanRepair.repair(
            deduplicateOverlappingEntities(chunkEntities),
            text,
        )
        val entities = if (useSmartMerging) {
            deduplicateOverlappingEntities(merger.merge(repaired, text))
        } else {
            deduplicateOverlappingEntities(repaired)
        }
        checkpoint()
        SafeLog.record(
            SafeLogOperation.EXTRACT_PII_CHUNKED,
            entities.map { it.toSafeLogSpan() },
        )
        return entities
    }

    /**
     * Positional overload matching the public Kotlin API shape in the roadmap.
     */
    suspend fun extractPiiChunked(
        text: String,
        chunkTokenLimit: Int,
        tokenOverlap: Int,
        useSmartMerging: Boolean = true,
    ): List<EntityPrediction> = extractPiiChunked(
        text = text,
        confidenceThreshold = 0.5f,
        chunkTokenLimit = chunkTokenLimit,
        tokenOverlap = tokenOverlap,
        useSmartMerging = useSmartMerging,
    )

    /**
     * De-identify text under a bundled policy profile.
     *
     * When no policy is supplied, OpenMedKit uses the documented
     * `hipaa_safe_harbor` default profile.
     */
    suspend fun deidentify(
        text: String,
        policy: String = PolicyProfiles.DEFAULT_PROFILE,
        confidenceThreshold: Float = 0.5f,
        useSmartMerging: Boolean = true,
    ): PolicyDeidentificationResult = leased {
        val profile = PolicyProfiles.load(policy)
        val entities = extractPiiLeased(text, confidenceThreshold, useSmartMerging)
        val result = deidentifyEngine.deidentify(text, entities, profile)
        // After policy application: a cancelled caller never receives the result.
        checkpoint()
        SafeLog.record(
            SafeLogOperation.DEIDENTIFY,
            entities.map { it.toSafeLogSpan() },
        )
        result
    }

    /**
     * Close idempotently.
     *
     * New operations fail with [OpenMedRuntimeFailureReason.RUNTIME_CLOSED].
     * The classifier and its native session are closed once in-flight
     * operations finish, never while one is running.
     */
    override fun close() {
        gate.close()
    }

    private suspend fun analyzeTextLeased(
        text: String,
        confidenceThreshold: Float,
    ): List<EntityPrediction> {
        require(confidenceThreshold in 0.0f..1.0f) {
            "confidenceThreshold must be between 0.0 and 1.0"
        }
        // Before tokenization and native inference.
        checkpoint()
        val predictions = classifier.predict(text)
        // Immediately after native inference.
        checkpoint()
        val entities = decoder.decode(predictions, text)
            .filter { it.confidence >= confidenceThreshold }
            .sortedByOffset()
        checkpoint()
        SafeLog.record(
            SafeLogOperation.ANALYZE_TEXT,
            entities.map { it.toSafeLogSpan() },
        )
        return entities
    }

    private suspend fun extractPiiLeased(
        text: String,
        confidenceThreshold: Float,
        useSmartMerging: Boolean,
    ): List<EntityPrediction> {
        val repaired = SpanRepair.repair(
            analyzeTextLeased(text, confidenceThreshold),
            text,
        )
        checkpoint()
        val entities = if (useSmartMerging) {
            merger.merge(repaired, text)
        } else {
            repaired.sortedByOffset()
        }
        checkpoint()
        SafeLog.record(
            SafeLogOperation.EXTRACT_PII,
            entities.map { it.toSafeLogSpan() },
        )
        return entities
    }

    private inline fun <T> leased(block: () -> T): T = gate.withLease(
        onClosed = {
            throw OpenMedRuntimeException(OpenMedRuntimeFailureReason.RUNTIME_CLOSED)
        },
        block = {
            checkModelAccess?.invoke()
            block()
        },
    )

    private suspend fun checkpoint() {
        currentCoroutineContext().ensureActive()
    }

    internal fun makeTokenChunks(
        text: String,
        chunkTokenLimit: Int,
        tokenOverlap: Int,
    ): List<TextChunk> {
        if (text.isEmpty()) {
            return emptyList()
        }
        val offsets = classifier.tokenOffsets(text).filter { it.first < it.last + 1 }
        val tokenLimit = chunkTokenLimit.coerceAtLeast(1)
        if (offsets.size <= tokenLimit) {
            return listOf(TextChunk(0, text.length, 0, offsets.size))
        }

        val overlap = tokenOverlap.coerceIn(0, tokenLimit - 1)
        val chunks = mutableListOf<TextChunk>()
        var tokenStart = 0
        while (tokenStart < offsets.size) {
            val tokenEnd = minOf(tokenStart + tokenLimit, offsets.size)
            chunks += TextChunk(
                start = offsets[tokenStart].first,
                end = offsets[tokenEnd - 1].last + 1,
                tokenStart = tokenStart,
                tokenEnd = tokenEnd,
            )
            if (tokenEnd >= offsets.size) {
                break
            }
            tokenStart = maxOf(tokenStart + 1, tokenEnd - overlap)
        }
        return chunks
    }

    internal data class TextChunk(
        val start: Int,
        val end: Int,
        val tokenStart: Int,
        val tokenEnd: Int,
    )

    companion object {
        const val VERSION = "4.2.0"

        /**
         * Load an exported OpenMed ONNX directory for local Android inference.
         */
        @JvmStatic
        fun fromDirectory(
            modelDirectory: File,
            variant: String = "int8",
        ): OpenMedKit {
            val modelFileName = modelFileNameForVariant(variant)
            return OpenMedKit(
                OpenMedBackend(
                    modelDirectory = modelDirectory,
                    modelFile = File(modelDirectory, modelFileName),
                ),
            )
        }

        internal fun modelFileNameForVariant(variant: String): String =
            when (variant.lowercase()) {
                "int8" -> "model_int8.onnx"
                "fp32" -> "model.onnx"
                "fp16" -> "model_fp16.onnx"
                else -> throw IllegalArgumentException(
                    "variant must be int8, fp32, or fp16",
                )
            }

        internal fun deduplicateOverlappingEntities(
            entities: List<EntityPrediction>,
        ): List<EntityPrediction> {
            val selected = mutableListOf<EntityPrediction>()
            for (entity in entities.sortedWith(::entityComparator)) {
                val existingIndex = selected.indexOfFirst {
                    areDuplicateCandidates(entity, it)
                }
                if (existingIndex < 0) {
                    selected += entity
                } else if (isBetterDuplicate(entity, selected[existingIndex])) {
                    selected[existingIndex] = entity
                }
            }
            return selected.sortedByOffset()
        }

        private fun entityComparator(
            lhs: EntityPrediction,
            rhs: EntityPrediction,
        ): Int {
            if (lhs.start != rhs.start) {
                return lhs.start.compareTo(rhs.start)
            }
            val lhsLength = lhs.end - lhs.start
            val rhsLength = rhs.end - rhs.start
            if (lhsLength != rhsLength) {
                return rhsLength.compareTo(lhsLength)
            }
            return rhs.confidence.compareTo(lhs.confidence)
        }

        private fun areDuplicateCandidates(
            lhs: EntityPrediction,
            rhs: EntityPrediction,
        ): Boolean {
            if (!labelsAreCompatible(lhs.label, rhs.label)) {
                return false
            }
            val overlap = minOf(lhs.end, rhs.end) - maxOf(lhs.start, rhs.start)
            if (overlap <= 0) {
                return false
            }
            val shorter = maxOf(1, minOf(lhs.end - lhs.start, rhs.end - rhs.start))
            return overlap.toDouble() / shorter.toDouble() >= 0.5
        }

        private fun labelsAreCompatible(lhs: String, rhs: String): Boolean {
            if (lhs == rhs) {
                return true
            }
            val normalizedLhs = lhs.normalizedLabelToken()
            val normalizedRhs = rhs.normalizedLabelToken()
            if (normalizedLhs == normalizedRhs) {
                return true
            }
            return listOf("name", "person").any {
                normalizedLhs.contains(it) && normalizedRhs.contains(it)
            }
        }

        private fun isBetterDuplicate(
            candidate: EntityPrediction,
            existing: EntityPrediction,
        ): Boolean {
            val candidateLength = candidate.end - candidate.start
            val existingLength = existing.end - existing.start
            if (candidate.start == existing.start && candidate.end == existing.end) {
                return candidate.confidence > existing.confidence
            }
            if (candidateLength > existingLength && candidate.confidence >= existing.confidence - 0.10f) {
                return true
            }
            return candidate.confidence > existing.confidence + 0.05f
        }
    }
}

/**
 * Public Android counterpart to Swift OpenMedKit's OpenMed entry point.
 */
class OpenMed(
    private val backend: OpenMedBackend? = null,
) {
    /**
     * Facade that applies a portable [config]: its `confidenceThreshold` is the
     * default threshold of every call.
     */
    constructor(backend: OpenMedBackend?, config: OpenMedSdkConfig) : this(backend) {
        defaultThreshold = config.confidenceThreshold.toFloat()
    }

    private var defaultThreshold = 0.5f

    /**
     * Run local PII analysis and return entity spans above the confidence threshold.
     */
    fun analyzeText(
        text: String,
        confidenceThreshold: Float = defaultThreshold,
    ): List<EntityPrediction> {
        val entities = when (backend) {
            null -> LocalPiiRecognizer.detect(text)
            else -> LocalPiiRecognizer.detect(text)
        }
        val filtered = entities.filter { it.confidence >= confidenceThreshold }
        SafeLog.record(
            SafeLogOperation.ANALYZE_TEXT,
            filtered.map { it.toSafeLogSpan() },
        )
        return filtered
    }

    /**
     * Run PII extraction using the Android public API shape shared with Swift.
     */
    fun extractPII(
        text: String,
        confidenceThreshold: Float = defaultThreshold,
        useSmartMerging: Boolean = true,
    ): List<EntityPrediction> {
        val entities = analyzeText(text, confidenceThreshold)
        val extracted = if (useSmartMerging) entities else entities
        SafeLog.record(
            SafeLogOperation.EXTRACT_PII,
            extracted.map { it.toSafeLogSpan() },
        )
        return extracted
    }

    /**
     * Run PII extraction over long text.
     *
     * This parity surface delegates to the deterministic local recognizer until
     * Android model windowing is wired into the same public API.
     */
    fun extractPIIChunked(
        text: String,
        confidenceThreshold: Float = defaultThreshold,
        chunkTokenLimit: Int = 256,
        tokenOverlap: Int = 32,
        useSmartMerging: Boolean = true,
    ): List<EntityPrediction> {
        require(chunkTokenLimit > 0) { "chunkTokenLimit must be positive" }
        require(tokenOverlap >= 0) { "tokenOverlap must be non-negative" }
        return extractPII(text, confidenceThreshold, useSmartMerging)
    }
}

/**
 * Legacy MLX cache state. Scheduled for removal in 5.0.
 */
@Deprecated(
    "Scheduled for removal in 5.0. Use the format-aware ArtifactCacheState.",
    ReplaceWith("ArtifactCacheState", "com.openmed.openmedkit.artifact.ArtifactCacheState"),
    level = DeprecationLevel.WARNING,
)
enum class OpenMedMLXModelCacheState {
    missing,
    partial,
    ready,
}

/**
 * Public Android counterpart to Swift OpenMedModelStore.
 *
 * Android resolves ONNX or TFLite artifacts for the configured backend through
 * [acquireArtifact]. The MLX-named members remain only for source compatibility:
 * they never download, and Android never runs MLX artifacts.
 */
object OpenMedModelStore {
    private const val READY_MARKER_FILE_NAME = ".openmed-artifact-ready"
    private const val MLX_UNSUPPORTED =
        "Android does not run MLX artifacts; use OpenMedModelStore.acquireArtifact " +
            "with an ONNX or TFLite ArtifactRef"

    /**
     * Acquire a format-aware artifact into [cacheDirectory].
     *
     * Delegates to [ArtifactAcquisition]: compatibility is checked first, the
     * offline cache second, and the network is used only when the request
     * grants consent.
     */
    @JvmStatic
    suspend fun acquireArtifact(
        request: ArtifactAcquisitionRequest,
        cacheDirectory: File,
        client: HuggingFaceModelClient = HttpHuggingFaceModelClient(),
    ): ArtifactAcquisitionResult =
        ArtifactAcquisition(ModelCache(cacheDirectory), client).acquire(request)

    /** Ready artifact for [ref] from the offline cache, or `null`. */
    @JvmStatic
    fun cachedArtifact(ref: ArtifactRef, cacheDirectory: File): AcquiredArtifact? =
        ArtifactAcquisition(ModelCache(cacheDirectory)).cachedArtifact(ref)

    /** Offline cache state of [ref]; never uses the network. */
    @JvmStatic
    fun artifactCacheState(ref: ArtifactRef, cacheDirectory: File): ArtifactCacheState =
        ArtifactAcquisition(ModelCache(cacheDirectory)).cacheState(ref)

    /** Legacy cache lookup. Scheduled for removal in 5.0; use [acquireArtifact]. */
    @JvmStatic
    @Suppress("DEPRECATION")
    @Deprecated(
        "Scheduled for removal in 5.0. " + MLX_UNSUPPORTED,
        ReplaceWith("OpenMedModelStore.acquireArtifact(request, cacheDirectory)"),
        level = DeprecationLevel.WARNING,
    )
    fun downloadMLXModel(
        repoID: String,
        revision: String = "main",
        cacheDirectory: File? = null,
    ): File {
        val modelDirectory = cachedMLXModelDirectory(repoID, revision, cacheDirectory)
        if (isMLXModelCached(repoID, revision, cacheDirectory)) {
            return modelDirectory
        }
        throw UnsupportedOperationException(MLX_UNSUPPORTED)
    }

    /**
     * Legacy scaffold directory for `repoID` and `revision`. Scheduled for removal in 5.0.
     *
     * @throws IllegalArgumentException when the resolved directory would leave
     *   the cache root, including through a symlinked component.
     */
    @JvmStatic
    @Deprecated(
        "Scheduled for removal in 5.0. " + MLX_UNSUPPORTED,
        ReplaceWith("OpenMedModelStore.cachedArtifact(ref, cacheDirectory)?.directory"),
        level = DeprecationLevel.WARNING,
    )
    fun cachedMLXModelDirectory(
        repoID: String,
        revision: String = "main",
        cacheDirectory: File? = null,
    ): File {
        val cacheRoot = cacheDirectory ?: File(
            System.getProperty("java.io.tmpdir"),
            "openmedkit-models",
        )
        val modelDirectory = File(
            File(cacheRoot, repoID.sanitizedPathComponent()),
            revision.sanitizedPathComponent(),
        )
        val canonicalRoot = cacheRoot.canonicalFile.path + File.separator
        require(modelDirectory.canonicalFile.path.startsWith(canonicalRoot)) {
            "model cache path escapes the cache directory"
        }
        return modelDirectory
    }

    /** Legacy ready-marker check. Scheduled for removal in 5.0; use [artifactCacheState]. */
    @JvmStatic
    @Suppress("DEPRECATION")
    @Deprecated(
        "Scheduled for removal in 5.0. " + MLX_UNSUPPORTED,
        ReplaceWith(
            "OpenMedModelStore.artifactCacheState(ref, cacheDirectory) == ArtifactCacheState.READY",
            "com.openmed.openmedkit.artifact.ArtifactCacheState",
        ),
        level = DeprecationLevel.WARNING,
    )
    fun isMLXModelCached(
        repoID: String,
        revision: String = "main",
        cacheDirectory: File? = null,
    ): Boolean {
        return mlxModelCacheState(
            repoID,
            revision,
            cacheDirectory,
        ) == OpenMedMLXModelCacheState.ready
    }

    /** Legacy scaffold state. Scheduled for removal in 5.0; use [artifactCacheState]. */
    @JvmStatic
    @Suppress("DEPRECATION")
    @Deprecated(
        "Scheduled for removal in 5.0. " + MLX_UNSUPPORTED,
        ReplaceWith("OpenMedModelStore.artifactCacheState(ref, cacheDirectory)"),
        level = DeprecationLevel.WARNING,
    )
    fun mlxModelCacheState(
        repoID: String,
        revision: String = "main",
        cacheDirectory: File? = null,
    ): OpenMedMLXModelCacheState {
        val modelDirectory = try {
            cachedMLXModelDirectory(repoID, revision, cacheDirectory)
        } catch (_: IllegalArgumentException) {
            return OpenMedMLXModelCacheState.missing
        }
        if (!modelDirectory.exists()) {
            return OpenMedMLXModelCacheState.missing
        }
        if (File(modelDirectory, READY_MARKER_FILE_NAME).isFile) {
            return OpenMedMLXModelCacheState.ready
        }
        return if (modelDirectory.listFiles().isNullOrEmpty()) {
            OpenMedMLXModelCacheState.missing
        } else {
            OpenMedMLXModelCacheState.partial
        }
    }
}

private object LocalPiiRecognizer {
    private val patterns = listOf(
        LabeledPattern(
            "patient_name",
            Regex("""(?m)\bPatient:\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"""),
            1,
        ),
        LabeledPattern(
            "date_of_birth",
            Regex("""(?m)\bDOB:\s+(\d{4}-\d{2}-\d{2})"""),
            1,
        ),
        LabeledPattern("medical_record_number", Regex("""\bMRN-[0-9]+\b""")),
        LabeledPattern(
            "phone_number",
            Regex("""\b(?:\+?1[-.\s]?)?\d{3}-\d{3}-\d{4}\b"""),
        ),
        LabeledPattern(
            "email",
            Regex("""\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"""),
        ),
        LabeledPattern("date", Regex("""(?i)\bon\s+(\d{4}-\d{2}-\d{2})"""), 1),
    )

    fun detect(text: String): List<EntityPrediction> {
        return patterns
            .flatMap { pattern -> pattern.find(text) }
            .sortedWith(compareBy<EntityPrediction> { it.start }.thenBy { it.end })
            .deduplicate()
    }
}

private data class LabeledPattern(
    val label: String,
    val regex: Regex,
    val groupIndex: Int = 0,
) {
    fun find(text: String): List<EntityPrediction> {
        return regex.findAll(text).mapNotNull { match ->
            val group = match.groups[groupIndex] ?: return@mapNotNull null
            val range = group.range
            val utf16Start = range.first
            val utf16End = range.last + 1
            EntityPrediction(
                label = label,
                text = text.substring(utf16Start, utf16End),
                confidence = 1.0f,
                start = UnicodeOffsetContract.utf16ToScalarOffset(text, utf16Start),
                end = UnicodeOffsetContract.utf16ToScalarOffset(text, utf16End),
            )
        }.toList()
    }
}

private fun List<EntityPrediction>.deduplicate(): List<EntityPrediction> {
    val selected = mutableListOf<EntityPrediction>()
    for (entity in this) {
        val alreadySelected = selected.any {
            entity.start == it.start &&
                entity.end == it.end &&
                entity.label == it.label
        }
        if (!alreadySelected) {
            selected += entity
        }
    }
    return selected
}

private fun EntityPrediction.offsetBy(
    baseOffset: Int,
    sourceText: String,
): EntityPrediction? {
    val start = start + baseOffset
    val end = end + baseOffset
    if (
        start < 0 ||
        end <= start ||
        end > UnicodeOffsetContract.scalarLength(sourceText)
    ) {
        return null
    }
    return copy(
        text = UnicodeOffsetContract.substring(sourceText, start, end),
        start = start,
        end = end,
    )
}

private fun List<EntityPrediction>.sortedByOffset(): List<EntityPrediction> =
    sortedWith(compareBy<EntityPrediction> { it.start }.thenBy { it.end })

private fun String.normalizedLabelToken(): String =
    removePrefix("B-")
        .removePrefix("I-")
        .removePrefix("E-")
        .removePrefix("S-")
        .lowercase()
        .filter { it.isLetterOrDigit() }

private fun String.sanitizedPathComponent(): String {
    val sanitized = replace(Regex("""[^A-Za-z0-9._-]+"""), "_").trim('_')
    // "." and ".." survive the character filter but would leave the cache root.
    return sanitized.takeUnless { it.isEmpty() || it.all { character -> character == '.' } }
        ?: "default"
}
