package org.dcm01.openclsidecar

import android.content.Context
import android.net.LocalServerSocket
import android.net.LocalSocket
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import org.json.JSONArray
import org.json.JSONObject
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.LinkedHashMap
import java.util.concurrent.atomic.AtomicBoolean

internal class LiteRTNpuSidecar(
    private val context: Context,
    private val allowedUid: Int,
    private val nativeBridge: NativeBridge,
) {
    @Volatile private var server: LocalServerSocket? = null
    @Volatile private var worker: Thread? = null
    @Volatile private var environment: Environment? = null
    @Volatile private var npuProvider: BuiltinNpuAcceleratorProvider? = null
    @Volatile private var thermalCache: String? = null
    @Volatile private var thermalCacheAtMs: Long = 0L
    @Volatile private var lastExecution = JSONObject().put("state", "not_run")
    @Volatile private var preparedRuntimeDirectory: String? = null
    private val running = AtomicBoolean(false)
    private val thermalLock = Any()
    private val modelSessionLock = Any()
    private val modelSessions = LinkedHashMap<String, ModelSession>(4, 0.75f, true)
    private val tensorGraphSessions = LinkedHashMap<String, TensorGraphSession>(4, 0.75f, true)
    private val verifiedModelFiles = LinkedHashMap<String, File>(4, 0.75f, true)

    val isRunning: Boolean
        get() = running.get() && worker?.isAlive == true

    fun start() {
        if (!running.compareAndSet(false, true)) return
        val runtimeDirectory = if (QnnRuntimeImporter.hasCompleteRuntime(context)) {
            QnnRuntimeImporter.runtimeDirectory(context)
        } else {
            File(context.applicationInfo.nativeLibraryDir)
        }
        val configureStatus = nativeBridge.nativeConfigureQnnRuntime(runtimeDirectory.absolutePath)
        if (configureStatus != 0) {
            Log.w(TAG, "Could not set ADSP_LIBRARY_PATH; native status=$configureStatus")
        }
        worker = Thread({ serve() }, "dcm01-litert-npu-sidecar").also { it.start() }
    }

    fun stop() {
        running.set(false)
        try {
            server?.close()
        } catch (_: IOException) {
        }
        val activeWorker = worker
        activeWorker?.join(1500)
        if (activeWorker?.isAlive != true) closeRuntimeResources()
        worker = null
        server = null
    }

    private fun serve() {
        try {
            LocalServerSocket(SOCKET_NAME).use { localServer ->
                server = localServer
                while (running.get()) {
                    val client = try {
                        localServer.accept()
                    } catch (error: IOException) {
                        if (running.get()) Log.w(TAG, "NPU socket accept failed", error)
                        break
                    }
                    client.use { handleClient(it) }
                }
            }
        } catch (error: IOException) {
            if (running.get()) Log.e(TAG, "NPU sidecar could not bind its local socket", error)
        } finally {
            running.set(false)
            server = null
            closeRuntimeResources()
        }
    }

    private fun closeRuntimeResources() {
        synchronized(modelSessionLock) {
            modelSessions.values.forEach { session ->
                try {
                    session.close()
                } catch (error: Exception) {
                    Log.w(TAG, "LiteRT model session cleanup failed", error)
                }
            }
            modelSessions.clear()
            tensorGraphSessions.values.forEach { session ->
                try {
                    session.close()
                } catch (error: Exception) {
                    Log.w(TAG, "LiteRT tensor graph session cleanup failed", error)
                }
            }
            tensorGraphSessions.clear()
        }
        synchronized(this) {
            try {
                environment?.close()
            } catch (error: Exception) {
                Log.w(TAG, "LiteRT environment cleanup failed", error)
            }
            environment = null
            npuProvider = null
        }
    }

    private fun handleClient(socket: LocalSocket) {
        val input = DataInputStream(socket.inputStream)
        val output = DataOutputStream(socket.outputStream)
        try {
            if (socket.peerCredentials.uid != allowedUid) {
                writeResponse(output, -3, "peer UID is not the configured Termux application UID".toByteArray())
                return
            }
            val magic = input.readInt()
            val version = input.readUnsignedShort()
            val operation = input.readUnsignedShort()
            val payloadSize = input.readInt()
            if (magic != MAGIC || version != VERSION || payloadSize !in 0..MAX_FRAME_BYTES) {
                writeResponse(output, -1, "invalid accelerator request header or frame size".toByteArray())
                return
            }
            val payload = ByteArray(payloadSize)
            input.readFully(payload)
            when (operation) {
                OP_PROBE -> {
                    if (payload.isNotEmpty()) {
                        writeResponse(output, -1, "probe operation does not accept a payload".toByteArray())
                        return
                    }
                    writeResponse(output, 0, probe().toByteArray(Charsets.UTF_8))
                }
                OP_RUN -> writeResponse(output, 0, runModel(payload, Accelerator.NPU))
                OP_RUN_NPU_PROFILE -> writeResponse(output, 0, runModel(payload, Accelerator.NPU, profile = true))
                OP_RUN_TENSORS -> writeResponse(output, 0, runTensorGraph(payload, Accelerator.NPU))
                OP_RUN_TENSORS_NPU_PROFILE -> writeResponse(output, 0, runTensorGraph(payload, Accelerator.NPU, profile = true))
                OP_RUN_TENSORS_GPU -> writeResponse(output, 0, runTensorGraph(payload, Accelerator.GPU))
                OP_RUN_TENSORS_CPU -> writeResponse(output, 0, runTensorGraph(payload, Accelerator.CPU))
                OP_RUN_TENSORS_REF -> writeResponse(
                    output, 0, runTensorGraph(payload, Accelerator.NPU, cachedModelReference = true),
                )
                OP_RUN_TENSORS_GPU_REF -> writeResponse(
                    output, 0, runTensorGraph(payload, Accelerator.GPU, cachedModelReference = true),
                )
                OP_RUN_TENSORS_CPU_REF -> writeResponse(
                    output, 0, runTensorGraph(payload, Accelerator.CPU, cachedModelReference = true),
                )
                OP_RUN_TENSORS_NPU_PROFILE_REF -> writeResponse(
                    output, 0, runTensorGraph(payload, Accelerator.NPU, profile = true, cachedModelReference = true),
                )
                OP_RUN_GPU -> writeResponse(output, 0, runModel(payload, Accelerator.GPU))
                OP_RUN_CPU -> writeResponse(output, 0, runModel(payload, Accelerator.CPU))
                OP_THERMAL -> {
                    if (payload.isNotEmpty()) {
                        writeResponse(output, -1, "thermal snapshot operation does not accept a payload".toByteArray())
                        return
                    }
                    writeResponse(output, 0, thermalSnapshot().toByteArray(Charsets.UTF_8))
                }
                else -> writeResponse(output, -1, "operation is not allowlisted".toByteArray())
            }
        } catch (error: ModelCacheMissException) {
            try {
                writeResponse(output, -4, (error.message ?: "model cache miss").toByteArray(Charsets.UTF_8))
            } catch (_: IOException) {
            }
        } catch (error: Exception) {
            val message = (error.message ?: error.javaClass.simpleName).take(512)
            try {
                writeResponse(output, -2, message.toByteArray(Charsets.UTF_8))
            } catch (_: IOException) {
            }
        }
    }

    private fun getProvider(): BuiltinNpuAcceleratorProvider {
        npuProvider?.let { return it }
        return synchronized(this) {
            npuProvider ?: BuiltinNpuAcceleratorProvider(context).also { npuProvider = it }
        }
    }

    private fun getEnvironment(): Environment {
        environment?.let { return it }
        return synchronized(this) {
            environment ?: run {
                val libraryDirectory = QnnRuntimeImporter.runtimeDirectory(context).absolutePath
                Environment.create(
                    context,
                    mapOf(
                        Environment.Option.DispatchLibraryDir to libraryDirectory,
                        Environment.Option.CompilerPluginLibraryDir to libraryDirectory,
                    ),
                    true,
                ).also { environment = it }
            }
        }
    }

    private fun nativeLibraryNames(): Set<String> {
        return sequenceOf(
            File(context.applicationInfo.nativeLibraryDir),
            QnnRuntimeImporter.runtimeDirectory(context),
        ).flatMap { directory -> directory.listFiles().orEmpty().asSequence() }
            .filter { it.isFile && it.name.endsWith(".so") }
            .map { it.name }
            .toSet()
    }

    private fun prepareQnnRuntimeLibraries() {
        val arch = QualcommNpuRuntimePolicy.hexagonArch(Build.SOC_MODEL.orEmpty())
        check(arch == QnnRuntimeArchive.HEXAGON_ARCH) {
            "this APK's Qualcomm runtime bundle is limited to SM8850 / Hexagon v81"
        }
        val runtimeDirectory = QnnRuntimeImporter.runtimeDirectory(context)
        val missing = QnnRuntimeImporter.missingRuntimeItems(context)
        check(missing.isEmpty()) {
            "Qualcomm QAIRT runtime is incomplete: ${missing.joinToString()}"
        }

        // Keep the dispatch/compiler plugins and QNN host libraries in one directory. LiteRT's
        // Qualcomm loader searches its configured shared-library directory before LD_LIBRARY_PATH.
        val packagedDirectory = File(context.applicationInfo.nativeLibraryDir)
        if (preparedRuntimeDirectory != runtimeDirectory.absolutePath) {
            listOf(
                "libLiteRtDispatch_Qualcomm.so",
                "libLiteRtCompilerPlugin_Qualcomm.so",
            ).forEach { name ->
                val source = File(packagedDirectory, name)
                check(source.isFile) { "LiteRT Qualcomm plugin is missing from this APK: $name" }
                source.copyTo(File(runtimeDirectory, name), overwrite = true)
            }
            preparedRuntimeDirectory = runtimeDirectory.absolutePath
        }

        val configureStatus = nativeBridge.nativeConfigureQnnRuntime(runtimeDirectory.absolutePath)
        check(configureStatus == 0) {
            "could not configure ADSP_LIBRARY_PATH; native status=$configureStatus"
        }
    }

    private fun probe(): String {
        var providerDeviceSupported = false
        var providerLibraryReady = false
        val socModel = Build.SOC_MODEL.orEmpty()
        val hexagonArch = QualcommNpuRuntimePolicy.hexagonArch(socModel)
        val deviceSupported = hexagonArch == QnnRuntimeArchive.HEXAGON_ARCH
        val presentLibraries = nativeLibraryNames()
        val missingLibraries = if (hexagonArch == null) {
            setOf("unsupported Qualcomm SoC")
        } else {
            QnnRuntimeImporter.missingLibraries(context)
        }
        val missingRuntimeItems = if (hexagonArch == null) {
            missingLibraries
        } else {
            QnnRuntimeImporter.missingRuntimeItems(context)
        }
        val qnnRuntimeFilesReady = missingRuntimeItems.isEmpty() && hexagonArch != null
        val gpuPluginPackaged = "libLiteRtClGlAccelerator.so" in presentLibraries
        var npuAcceleratorListed = false
        var environmentError: String? = null
        var runtimeLoadError: String? = null
        if (qnnRuntimeFilesReady) {
            try {
                prepareQnnRuntimeLibraries()
            } catch (error: Exception) {
                runtimeLoadError = (error.message ?: error.javaClass.simpleName).take(512)
            }
        }

        try {
            val provider = getProvider()
            providerDeviceSupported = runCatching { provider.isDeviceSupported() }.getOrDefault(false)
            providerLibraryReady = provider.isLibraryReady()
            val qnnRuntimeReady = QualcommNpuRuntimePolicy.isReady(
                deviceSupported = deviceSupported,
                providerLibraryReady = providerLibraryReady,
                hexagonArch = hexagonArch,
                missingLibraries = missingRuntimeItems,
            ) && runtimeLoadError == null
            if (qnnRuntimeReady) {
                try {
                    npuAcceleratorListed = getEnvironment()
                        .getAvailableAccelerators()
                        .contains(Accelerator.NPU)
                } catch (error: Exception) {
                    environmentError = (error.message ?: error.javaClass.simpleName).take(512)
                }
            }

            val executionSnapshot = JSONObject(lastExecution.toString())
            val npuAvailable = qnnRuntimeReady && npuAcceleratorListed
            val available = JSONArray().put("CPU")
            if (npuAvailable) available.put("NPU")
            val result = JSONObject()
                .put("backend", "LiteRT")
                .put("runtime", "standalone_litert_compiled_model")
                .put("runtime_version", LITERT_VERSION)
                .put("soc_model", socModel)
                .put("device_model", Build.MODEL.orEmpty())
                .put("hardware", Build.HARDWARE.orEmpty())
                .put("android_sdk", Build.VERSION.SDK_INT)
                .put("primary_abi", Build.SUPPORTED_ABIS.firstOrNull().orEmpty())
                .put("npu_backend_family", "qualcomm_qnn_htp")
                .put("hexagon_arch", hexagonArch ?: JSONObject.NULL)
                .put("requested_accelerator", "NPU")
                .put("npu_device_supported", deviceSupported)
                .put("npu_provider_device_supported", providerDeviceSupported)
                .put("npu_library_ready", providerLibraryReady)
                .put("qnn_runtime_files_ready", qnnRuntimeFilesReady)
                .put("qnn_runtime_ready", qnnRuntimeReady)
                .put("qnn_runtime_load_error", runtimeLoadError ?: JSONObject.NULL)
                .put("npu_available", npuAvailable)
                .put("npu_accelerator_listed", npuAcceleratorListed)
                .put("qnn_runtime_libraries_missing", JSONArray(missingLibraries.toList()))
                .put("qnn_runtime_items_missing", JSONArray(missingRuntimeItems.toList()))
                .put("gpu_plugin_packaged", gpuPluginPackaged)
                .put("cpu_available", true)
                .put("available_accelerators", available)
                .put("availability_scope", "NPU runtime enumeration; GPU plugin packaging only until explicit inference; CPU baseline")
                .put("tensor_graph_cache_reference_supported", true)
                .put("cpu_gpu_fallback", false)
                .put(
                    "hardware_execution_fully_confirmed",
                    executionSnapshot.optBoolean("hardware_execution_fully_confirmed", false),
                )
                .put(
                    "npu_execution_fully_confirmed",
                    executionSnapshot.optBoolean("npu_execution_confirmed", false),
                )
                .put(
                    "gpu_execution_fully_confirmed",
                    executionSnapshot.optBoolean("gpu_execution_confirmed", false),
                )
                .put("last_execution", executionSnapshot)

            if (!npuAvailable) {
                val reason = when {
                    runtimeLoadError != null -> runtimeLoadError
                    hexagonArch == null -> "unsupported Qualcomm SoC; SOC_MODEL=$socModel"
                    !providerLibraryReady -> "LiteRT Qualcomm compiler/dispatch plugin is not ready"
                    missingRuntimeItems.isNotEmpty() -> "QAIRT runtime items are missing: ${missingRuntimeItems.joinToString()}"
                    !npuAcceleratorListed -> environmentError ?: "LiteRT did not list the NPU accelerator"
                    else -> "NPU runtime is not ready"
                }
                result.put("npu_error", reason)
            }
            if (environmentError != null) result.put("environment_error", environmentError)
            return result.toString()
        } catch (error: Exception) {
            return JSONObject()
                .put("backend", "LiteRT")
                .put("runtime", "standalone_litert_compiled_model")
                .put("runtime_version", LITERT_VERSION)
                .put("soc_model", socModel)
                .put("device_model", Build.MODEL.orEmpty())
                .put("hardware", Build.HARDWARE.orEmpty())
                .put("android_sdk", Build.VERSION.SDK_INT)
                .put("primary_abi", Build.SUPPORTED_ABIS.firstOrNull().orEmpty())
                .put("npu_backend_family", "qualcomm_qnn_htp")
                .put("hexagon_arch", hexagonArch ?: JSONObject.NULL)
                .put("npu_device_supported", deviceSupported)
                .put("npu_provider_device_supported", providerDeviceSupported)
                .put("npu_library_ready", providerLibraryReady)
                .put("qnn_runtime_files_ready", qnnRuntimeFilesReady)
                .put("qnn_runtime_ready", false)
                .put("qnn_runtime_load_error", runtimeLoadError ?: JSONObject.NULL)
                .put("npu_available", false)
                .put("qnn_runtime_libraries_missing", JSONArray(missingLibraries.toList()))
                .put("qnn_runtime_items_missing", JSONArray(missingRuntimeItems.toList()))
                .put("gpu_plugin_packaged", gpuPluginPackaged)
                .put("cpu_available", true)
                .put("available_accelerators", JSONArray().put("CPU"))
                .put("hardware_execution_fully_confirmed", false)
                .put("npu_execution_fully_confirmed", false)
                .put("gpu_execution_fully_confirmed", false)
                .put("error", (error.message ?: error.javaClass.simpleName).take(512))
                .toString()
        }
    }

    private fun thermalSnapshot(): String = synchronized(thermalLock) {
        val now = SystemClock.elapsedRealtime()
        val cached = thermalCache
        if (cached != null && now - thermalCacheAtMs < THERMAL_SAMPLE_INTERVAL_MS) {
            return@synchronized cached
        }
        val power = context.getSystemService(PowerManager::class.java)
        val status = power.currentThermalStatus
        val headroom = power.getThermalHeadroom(THERMAL_FORECAST_SECONDS)
        val result = JSONObject()
            .put("source", "Android PowerManager Thermal API")
            .put("thermal_status", status)
            .put("thermal_status_name", thermalStatusName(status))
            .put("thermal_headroom_30s", if (headroom.isFinite()) headroom.toDouble() else JSONObject.NULL)
            .put("headroom_supported", headroom.isFinite())
            .put("forecast_seconds", THERMAL_FORECAST_SECONDS)
            .put("sample_interval_seconds", THERMAL_SAMPLE_INTERVAL_MS / 1000)
            .toString()
        thermalCache = result
        thermalCacheAtMs = now
        result
    }

    private fun thermalStatusName(status: Int): String = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> "none"
        PowerManager.THERMAL_STATUS_LIGHT -> "light"
        PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
        PowerManager.THERMAL_STATUS_SEVERE -> "severe"
        PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
        PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
        PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
        else -> "unknown"
    }

    private fun runModel(
        payload: ByteArray,
        accelerator: Accelerator,
        profile: Boolean = false,
    ): ByteArray {
        if (payload.size < 8) throw IllegalArgumentException("inference payload is truncated")
        val header = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        val modelSize = header.int
        val inputCount = header.int
        if (modelSize !in 1..MAX_MODEL_BYTES || inputCount !in 1..MAX_TENSOR_ELEMENTS) {
            throw IllegalArgumentException("model or tensor size is outside the supported bound")
        }
        val expected = 8L + modelSize.toLong() + inputCount.toLong() * Float.SIZE_BYTES
        if (expected != payload.size.toLong()) {
            throw IllegalArgumentException("inference payload size does not match its dimensions")
        }
        val modelBytes = ByteArray(modelSize)
        header.get(modelBytes)
        val inputValues = FloatArray(inputCount) { header.getFloat() }
        if (inputValues.any { !it.isFinite() }) {
            throw IllegalArgumentException("input tensor must contain only finite float32 values")
        }

        val modelDigest = MessageDigest.getInstance("SHA-256").digest(modelBytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        val sessionKey = "${accelerator.name}:${if (profile) "profile" else "normal"}:$modelDigest"
        val initStartedAt = SystemClock.elapsedRealtimeNanos()

        return try {
            synchronized(modelSessionLock) {
                val existing = modelSessions[sessionKey]
                val (session, created) = if (existing != null) {
                    existing to false
                } else {
                    createModelSession(
                        sessionKey = sessionKey,
                        modelDigest = modelDigest,
                        modelBytes = modelBytes,
                        accelerator = accelerator,
                        profile = profile,
                    ).also { modelSessions[sessionKey] = it }
                        .let { it to true }
                }
                val initializationMs = (SystemClock.elapsedRealtimeNanos() - initStartedAt) / 1_000_000.0
                val inferenceStartedAt = SystemClock.elapsedRealtimeNanos()
                session.inputBuffers[0].writeFloat(inputValues)
                session.model.run(session.inputBuffers, session.outputBuffers)
                val inferenceMs = (SystemClock.elapsedRealtimeNanos() - inferenceStartedAt) / 1_000_000.0
                val result = session.outputBuffers[0].readFloat()
                if (result.size > MAX_TENSOR_ELEMENTS || result.any { !it.isFinite() }) {
                    throw IllegalStateException("output tensor is invalid or exceeds the supported bound")
                }

                lastExecution = JSONObject()
                    .put("state", "completed")
                    .put("requested_accelerator", accelerator.toString())
                    .put("compiled_model_run_succeeded", true)
                    .put("session_reused", !created)
                    .put("model_initialization_ms", initializationMs)
                    .put("inference_ms", inferenceMs)
                    .put("output_elements", result.size)
                    .put("model_sha256", modelDigest)
                    .put("npu_only_mode", false)
                    .put("cpu_fallback_disabled", accelerator != Accelerator.NPU && accelerator != Accelerator.CPU)
                    .put("npu_request_succeeded", accelerator == Accelerator.NPU)
                    .put("cpu_partial_compilation_allowed", accelerator == Accelerator.NPU)
                    .put("npu_execution_confirmed", false)
                    .put("gpu_execution_confirmed", false)
                    .put("hardware_execution_fully_confirmed", false)
                    .put("profiling_mode", if (accelerator == Accelerator.NPU && profile) "OPTRACE" else "OFF")
                    .put(
                        "execution_evidence",
                        when (accelerator) {
                            Accelerator.NPU -> "Accelerator.NPU requested; LiteRT 2.3.2 may add CPU for partially compiled models; operator placement is not proven by run completion"
                            Accelerator.GPU -> "Accelerator.GPU requested; CompiledModel.run returned; device placement was not separately traced"
                            else -> "Accelerator.CPU requested; CompiledModel.run returned"
                        },
                    )

                val response = ByteBuffer.allocate(result.size * Float.SIZE_BYTES)
                    .order(ByteOrder.BIG_ENDIAN)
                result.forEach { response.putFloat(it) }
                evictExcessSessions()
                response.array()
            }
        } catch (error: Exception) {
            lastExecution = JSONObject()
                .put("state", "failed")
                .put("requested_accelerator", accelerator.toString())
                .put("compiled_model_run_succeeded", false)
                .put("model_sha256", modelDigest)
                .put("error", (error.message ?: error.javaClass.simpleName).take(512))
                .put("npu_only_mode", false)
                .put("cpu_fallback_disabled", accelerator != Accelerator.NPU && accelerator != Accelerator.CPU)
                .put("npu_request_succeeded", false)
                .put("cpu_partial_compilation_allowed", accelerator == Accelerator.NPU)
                .put("npu_execution_confirmed", false)
                .put("gpu_execution_confirmed", false)
                .put("hardware_execution_fully_confirmed", false)
            synchronized(modelSessionLock) {
                modelSessions.remove(sessionKey)?.let { failedSession ->
                    try { failedSession.close() } catch (closeError: Exception) {
                        Log.w(TAG, "Failed model session cleanup failed", closeError)
                    }
                }
            }
            throw error
        }
    }


    private fun runTensorGraph(
        payload: ByteArray,
        accelerator: Accelerator,
        profile: Boolean = false,
        cachedModelReference: Boolean = false,
    ): ByteArray {
        val request = LiteRTTensorProtocol.decodeRequest(payload, modelReference = cachedModelReference)
        val modelDigest = request.modelSha256
        val graphSignature = buildString {
            append(request.signature).append("#")
            request.inputs.forEach { tensor ->
                append(tensor.name).append(':').append(tensor.dtype.name)
                    .append(':').append(tensor.shape.joinToString("x")).append(';')
            }
            append("->")
            request.outputNames.forEach { append(it).append(';') }
        }
        val signatureDigest = MessageDigest.getInstance("SHA-256")
            .digest(graphSignature.toByteArray(Charsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        // All signatures of one model/accelerator/profile share a CompiledModel.
        // Only their named TensorBuffers are separately cached.
        val sessionKey = "tensor:${accelerator.name}:${if (profile) "profile" else "normal"}:$modelDigest"
        val signatureCacheKey = "${request.signature}:$signatureDigest"
        val initStartedAt = SystemClock.elapsedRealtimeNanos()

        return try {
            synchronized(modelSessionLock) {
                val existing = tensorGraphSessions[sessionKey]
                val (session, created) = if (existing != null) {
                    existing to false
                } else {
                    val modelFile = resolveCachedModelFile(request)
                    createTensorGraphSession(
                        modelDigest = modelDigest,
                        modelFile = modelFile,
                        accelerator = accelerator,
                        profile = profile,
                    ).also { tensorGraphSessions[sessionKey] = it }.let { it to true }
                }
                val existingSignature = session.signatures[signatureCacheKey]
                val signatureBuffers = existingSignature ?: createTensorSignatureBuffers(
                    session.model,
                    request,
                ).also { createdBuffers ->
                    session.signatures[signatureCacheKey] = createdBuffers
                    evictExcessTensorSignatures(session)
                }
                val signatureReused = existingSignature != null
                val initializationMs = (SystemClock.elapsedRealtimeNanos() - initStartedAt) / 1_000_000.0

                request.inputs.forEach { tensor ->
                    writeWireTensor(signatureBuffers.inputBuffers.getValue(tensor.name), tensor)
                }
                val signatureInputs = request.inputs.associate { tensor ->
                    tensor.name to signatureBuffers.inputBuffers.getValue(tensor.name)
                }
                val signatureOutputs = request.outputNames.associate { name ->
                    name to signatureBuffers.outputBuffers.getValue(name)
                }
                val inferenceStartedAt = SystemClock.elapsedRealtimeNanos()
                session.model.run(signatureInputs, signatureOutputs, request.signature)
                val inferenceMs = (SystemClock.elapsedRealtimeNanos() - inferenceStartedAt) / 1_000_000.0

                val outputs = request.outputNames.map { name ->
                    val (dtype, shape) = signatureBuffers.outputSpecs.getValue(name)
                    readWireTensor(name, dtype, shape, signatureBuffers.outputBuffers.getValue(name))
                }
                val outputElements = outputs.sumOf { tensor ->
                    tensor.shape.fold(1L) { total, dimension -> total * dimension.toLong() }
                }
                check(outputElements <= LiteRTTensorProtocol.MAX_TENSOR_ELEMENTS) {
                    "output tensors exceed the supported element limit"
                }

                lastExecution = JSONObject()
                    .put("state", "completed")
                    .put("requested_accelerator", accelerator.toString())
                    .put("compiled_model_run_succeeded", true)
                    .put("session_reused", !created)
                    .put("signature_buffers_reused", signatureReused)
                    .put("cached_signature_count", session.signatures.size)
                    .put("model_initialization_ms", initializationMs)
                    .put("inference_ms", inferenceMs)
                    .put("input_tensor_count", request.inputs.size)
                    .put("output_tensor_count", outputs.size)
                    .put("output_elements", outputElements)
                    .put("model_sha256", modelDigest)
                    .put("graph_signature_sha256", signatureDigest)
                    .put("graph_signature", request.signature)
                    .put("npu_only_mode", false)
                    .put("cpu_fallback_disabled", accelerator != Accelerator.NPU && accelerator != Accelerator.CPU)
                    .put("npu_request_succeeded", accelerator == Accelerator.NPU)
                    .put("cpu_partial_compilation_allowed", accelerator == Accelerator.NPU)
                    .put("npu_execution_confirmed", false)
                    .put("gpu_execution_confirmed", false)
                    .put("hardware_execution_fully_confirmed", false)
                    .put("profiling_mode", if (accelerator == Accelerator.NPU && profile) "OPTRACE" else "OFF")
                    .put(
                        "execution_evidence",
                        when (accelerator) {
                            Accelerator.NPU -> "NPU requested; LiteRT 2.3.2 may add CPU for partially compiled models; per-operator placement requires Qualcomm profiling evidence"
                            Accelerator.GPU -> "GPU requested; compiled graph run returned; device placement was not separately traced"
                            else -> "CPU requested; compiled graph run returned"
                        },
                    )
                evictExcessTensorGraphSessions()
                pruneCachedModelFiles()
                LiteRTTensorProtocol.encodeResponse(outputs)
            }
        } catch (error: Exception) {
            lastExecution = JSONObject()
                .put("state", "failed")
                .put("requested_accelerator", accelerator.toString())
                .put("compiled_model_run_succeeded", false)
                .put("model_sha256", modelDigest)
                .put("graph_signature_sha256", signatureDigest)
                .put("graph_signature", request.signature)
                .put("error", (error.message ?: error.javaClass.simpleName).take(512))
                .put("npu_only_mode", false)
                .put("cpu_fallback_disabled", accelerator != Accelerator.NPU && accelerator != Accelerator.CPU)
                .put("npu_request_succeeded", false)
                .put("cpu_partial_compilation_allowed", accelerator == Accelerator.NPU)
                .put("npu_execution_confirmed", false)
                .put("gpu_execution_confirmed", false)
                .put("hardware_execution_fully_confirmed", false)
            synchronized(modelSessionLock) {
                tensorGraphSessions.remove(sessionKey)?.let { failedSession ->
                    try { failedSession.close() } catch (closeError: Exception) {
                        Log.w(TAG, "Failed tensor graph session cleanup failed", closeError)
                    }
                }
                pruneCachedModelFiles()
            }
            throw error
        }
    }

    private fun createTensorGraphSession(
        modelDigest: String,
        modelFile: File,
        accelerator: Accelerator,
        profile: Boolean,
    ): TensorGraphSession {
        val runtimeEnvironment = when (accelerator) {
            Accelerator.NPU -> {
                requireNpuReady()
                getEnvironment()
            }
            Accelerator.GPU -> {
                check(gpuPluginPackaged()) {
                    "LiteRT GPU accelerator library is not packaged in this APK"
                }
                null
            }
            Accelerator.CPU -> null
            else -> throw IllegalArgumentException("accelerator is not allowlisted")
        }
        val options = when (accelerator) {
            Accelerator.NPU -> CompiledModel.Options(
                QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.NPU),
            ).apply {
                qualcommOptions = CompiledModel.QualcommOptions(
                    logLevel = if (profile) {
                        CompiledModel.QualcommOptions.LogLevel.INFO
                    } else {
                        CompiledModel.QualcommOptions.LogLevel.WARN
                    },
                    htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE,
                    profiling = if (profile) {
                        CompiledModel.QualcommOptions.Profiling.OPTRACE
                    } else {
                        CompiledModel.QualcommOptions.Profiling.OFF
                    },
                )
            }
            Accelerator.GPU -> CompiledModel.Options(
                QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.GPU),
            )
            Accelerator.CPU -> CompiledModel.Options(
                QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.CPU),
            )
            else -> throw IllegalArgumentException("accelerator is not allowlisted")
        }
        val compiled = CompiledModel.create(modelFile.absolutePath, options, runtimeEnvironment)
        return TensorGraphSession(modelFile = modelFile, model = compiled, modelDigest = modelDigest)
    }

    private fun createTensorSignatureBuffers(
        compiled: CompiledModel,
        request: LiteRTTensorGraphRequest,
    ): TensorGraphSignatureBuffers {
        val inputBuffers = linkedMapOf<String, TensorBuffer>()
        val outputBuffers = linkedMapOf<String, TensorBuffer>()
        val outputSpecs = linkedMapOf<String, Pair<LiteRTWireDType, List<Int>>>()
        try {
            request.inputs.forEach { tensor ->
                val actual = compiled.getInputTensorType(tensor.name, request.signature)
                validateTensorContract(tensor.name, actual, tensor.dtype, tensor.shape)
                inputBuffers[tensor.name] = compiled.createInputBuffer(tensor.name, request.signature)
            }
            request.outputNames.forEach { name ->
                val actual = compiled.getOutputTensorType(name, request.signature)
                val (dtype, shape) = tensorContract(actual)
                outputBuffers[name] = compiled.createOutputBuffer(name, request.signature)
                outputSpecs[name] = dtype to shape
            }
            return TensorGraphSignatureBuffers(
                inputBuffers = inputBuffers,
                outputBuffers = outputBuffers,
                outputSpecs = outputSpecs,
            )
        } catch (error: Exception) {
            inputBuffers.values.forEach { try { it.close() } catch (_: Exception) {} }
            outputBuffers.values.forEach { try { it.close() } catch (_: Exception) {} }
            throw error
        }
    }

    private fun evictExcessTensorSignatures(session: TensorGraphSession) {
        while (session.signatures.size > MAX_CACHED_TENSOR_SIGNATURES) {
            val iterator = session.signatures.entries.iterator()
            if (!iterator.hasNext()) return
            val eldest = iterator.next()
            iterator.remove()
            eldest.value.close()
        }
    }

    private fun evictExcessTensorGraphSessions() {
        while (tensorGraphSessions.size > MAX_CACHED_TENSOR_GRAPH_SESSIONS) {
            val iterator = tensorGraphSessions.entries.iterator()
            if (!iterator.hasNext()) return
            val eldest = iterator.next()
            iterator.remove()
            eldest.value.close()
        }
    }

    private fun resolveCachedModelFile(request: LiteRTTensorGraphRequest): File {
        val digest = request.modelSha256
        check(digest.matches(Regex("[0-9a-f]{64}"))) {
            "model SHA-256 must be a lowercase 64-character hex digest"
        }
        val directory = File(context.cacheDir, "dcm01-models")
        check((directory.isDirectory || directory.mkdirs()) && directory.isDirectory) {
            "could not create the private LiteRT model cache"
        }
        val destination = File(directory, "$digest.tflite")
        val modelBytes = request.modelBytes

        if (request.modelReference) {
            if (!destination.isFile || destination.length() !in 1L..MAX_MODEL_BYTES.toLong()) {
                verifiedModelFiles.remove(digest)
                destination.delete()
                throw ModelCacheMissException("cached TFLite model is missing; resend model bytes")
            }
            if (digest !in verifiedModelFiles) {
                val actual = sha256File(destination)
                if (actual != digest) {
                    destination.delete()
                    verifiedModelFiles.remove(digest)
                    throw ModelCacheMissException("cached TFLite model failed SHA-256 verification; resend model bytes")
                }
                verifiedModelFiles[digest] = destination
            }
        } else {
            check(modelBytes.size in 1..MAX_MODEL_BYTES) {
                "TFLite model is outside the supported cache size"
            }
            val actual = MessageDigest.getInstance("SHA-256").digest(modelBytes)
                .joinToString("") { "%02x".format(it.toInt() and 0xff) }
            require(actual == digest) { "uploaded TFLite model SHA-256 does not match its request" }

            val existingValid = destination.isFile &&
                destination.length() == modelBytes.size.toLong() &&
                (digest in verifiedModelFiles || sha256File(destination) == digest)
            if (!existingValid) {
                destination.delete()
                val temporary = File.createTempFile("dcm01-model-", ".tmp", directory)
                try {
                    temporary.outputStream().use { it.write(modelBytes) }
                    if (!temporary.renameTo(destination)) {
                        throw IOException("could not commit the TFLite model cache file")
                    }
                } finally {
                    temporary.delete()
                }
            }
            verifiedModelFiles[digest] = destination
        }

        destination.setLastModified(System.currentTimeMillis())
        verifiedModelFiles[digest] = destination
        return destination
    }

    private fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun pruneCachedModelFiles() {
        val directory = File(context.cacheDir, "dcm01-models")
        val files = directory.listFiles().orEmpty()
            .filter { it.isFile && it.name.matches(Regex("[0-9a-f]{64}\\.tflite")) }
            .sortedBy { it.lastModified() }
        val activeDigests = (modelSessions.values.mapNotNull { it.modelDigest } +
            tensorGraphSessions.values.map { it.modelDigest }).toSet()
        var excess = files.size - MAX_CACHED_MODEL_FILES
        if (excess <= 0) return
        for (file in files) {
            if (excess <= 0) break
            val digest = file.name.removeSuffix(".tflite")
            if (digest in activeDigests) continue
            if (file.delete()) {
                verifiedModelFiles.remove(digest)
                excess -= 1
            }
        }
    }

    private class ModelCacheMissException(message: String) : IOException(message)

    private fun validateTensorContract(
        name: String,
        actual: TensorType,
        expectedDtype: LiteRTWireDType,
        expectedShape: List<Int>,
    ) {
        val (actualDtype, actualShape) = tensorContract(actual)
        check(actualDtype == expectedDtype) {
            "tensor '$name' dtype mismatch: requested $expectedDtype but model requires $actualDtype"
        }
        check(actualShape == expectedShape) {
            "tensor '$name' shape mismatch: requested $expectedShape but model requires $actualShape"
        }
    }

    private fun tensorContract(actual: TensorType): Pair<LiteRTWireDType, List<Int>> {
        val dtype = when (actual.elementType) {
            TensorType.ElementType.FLOAT -> LiteRTWireDType.FLOAT32
            TensorType.ElementType.INT -> LiteRTWireDType.INT32
            TensorType.ElementType.INT8 -> LiteRTWireDType.INT8
            TensorType.ElementType.BOOLEAN -> LiteRTWireDType.BOOL
            TensorType.ElementType.INT64 -> LiteRTWireDType.INT64
        }
        val shape = actual.layout?.dimensions
            ?: throw IllegalArgumentException("model tensor has no concrete shape metadata")
        check(shape.size <= 8 && shape.all { it > 0 }) {
            "dynamic or unsupported tensor dimensions are not accepted by this adapter"
        }
        check(shape.fold(1L) { total, dimension -> total * dimension.toLong() } <=
            LiteRTTensorProtocol.MAX_TENSOR_ELEMENTS) {
            "model tensor exceeds the supported element limit"
        }
        return dtype to shape
    }

    private fun writeWireTensor(buffer: TensorBuffer, tensor: LiteRTWireTensor) {
        val values = ByteBuffer.wrap(tensor.data).order(ByteOrder.BIG_ENDIAN)
        val count = tensor.shape.fold(1) { total, dimension -> total * dimension }
        when (tensor.dtype) {
            LiteRTWireDType.FLOAT32 -> buffer.writeFloat(FloatArray(count) { values.float })
            LiteRTWireDType.INT32 -> buffer.writeInt(IntArray(count) { values.int })
            LiteRTWireDType.INT8 -> buffer.writeInt8(tensor.data)
            LiteRTWireDType.BOOL -> buffer.writeBoolean(BooleanArray(count) { values.get().toInt() != 0 })
            LiteRTWireDType.INT64 -> buffer.writeLong(LongArray(count) { values.long })
        }
    }

    private fun readWireTensor(
        name: String,
        dtype: LiteRTWireDType,
        shape: List<Int>,
        buffer: TensorBuffer,
    ): LiteRTWireTensor {
        val count = shape.fold(1) { total, dimension -> total * dimension }
        val bytes = when (dtype) {
            LiteRTWireDType.FLOAT32 -> {
                val values = buffer.readFloat()
                check(values.size == count && values.all { it.isFinite() }) {
                    "float32 output '$name' has an invalid element count or non-finite value"
                }
                ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.BIG_ENDIAN)
                    .apply { values.forEach(::putFloat) }.array()
            }
            LiteRTWireDType.INT32 -> {
                val values = buffer.readInt()
                check(values.size == count) { "int32 output '$name' has an invalid element count" }
                ByteBuffer.allocate(values.size * Int.SIZE_BYTES).order(ByteOrder.BIG_ENDIAN)
                    .apply { values.forEach(::putInt) }.array()
            }
            LiteRTWireDType.INT8 -> {
                buffer.readInt8().also { check(it.size == count) { "int8 output '$name' has an invalid element count" } }
            }
            LiteRTWireDType.BOOL -> {
                val values = buffer.readBoolean()
                check(values.size == count) { "bool output '$name' has an invalid element count" }
                ByteArray(values.size) { if (values[it]) 1 else 0 }
            }
            LiteRTWireDType.INT64 -> {
                val values = buffer.readLong()
                check(values.size == count) { "int64 output '$name' has an invalid element count" }
                ByteBuffer.allocate(values.size * Long.SIZE_BYTES).order(ByteOrder.BIG_ENDIAN)
                    .apply { values.forEach(::putLong) }.array()
            }
        }
        return LiteRTWireTensor(name, dtype, shape, bytes)
    }

    private fun createModelSession(
        sessionKey: String,
        modelDigest: String,
        modelBytes: ByteArray,
        accelerator: Accelerator,
        profile: Boolean,
    ): ModelSession {
        val runtimeEnvironment = when (accelerator) {
            Accelerator.NPU -> {
                requireNpuReady()
                getEnvironment()
            }
            Accelerator.GPU -> {
                check(gpuPluginPackaged()) {
                    "LiteRT GPU accelerator library is not packaged in this APK"
                }
                null
            }
            Accelerator.CPU -> null
            else -> throw IllegalArgumentException("accelerator is not allowlisted")
        }

        val modelFile = File(context.cacheDir, "dcm01-${accelerator.name.lowercase()}-$modelDigest.tflite")
        if (!modelFile.isFile || modelFile.length() != modelBytes.size.toLong()) {
            modelFile.writeBytes(modelBytes)
        }

        var compiled: CompiledModel? = null
        var inputs: List<TensorBuffer> = emptyList()
        var outputs: List<TensorBuffer> = emptyList()
        try {
            val options = when (accelerator) {
                Accelerator.NPU -> CompiledModel.Options(
                    QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.NPU),
                ).apply {
                        qualcommOptions = CompiledModel.QualcommOptions(
                            logLevel = if (profile) {
                                CompiledModel.QualcommOptions.LogLevel.INFO
                            } else {
                                CompiledModel.QualcommOptions.LogLevel.WARN
                            },
                            htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE,
                            profiling = if (profile) {
                                CompiledModel.QualcommOptions.Profiling.OPTRACE
                            } else {
                                CompiledModel.QualcommOptions.Profiling.OFF
                            },
                        )
                    }
                Accelerator.GPU -> CompiledModel.Options(
                    QualcommNpuRuntimePolicy.strictAcceleratorSet(Accelerator.GPU),
                )
                Accelerator.CPU -> CompiledModel.Options(
                    QualcommNpuRuntimePolicy.strictAcceleratorSet(Accelerator.CPU),
                )
                else -> throw IllegalArgumentException("accelerator is not allowlisted")
            }
            compiled = CompiledModel.create(modelFile.absolutePath, options, runtimeEnvironment)
            inputs = compiled.createInputBuffers()
            outputs = compiled.createOutputBuffers()
            if (inputs.size != 1 || outputs.isEmpty()) {
                throw IllegalArgumentException(
                    "sidecar currently supports one float32 input tensor and at least one output tensor",
                )
            }
            return ModelSession(
                modelFile = modelFile,
                model = compiled,
                inputBuffers = inputs,
                outputBuffers = outputs,
            )
        } catch (error: Exception) {
            inputs.forEach { try { it.close() } catch (_: Exception) {} }
            outputs.forEach { try { it.close() } catch (_: Exception) {} }
            try { compiled?.close() } catch (_: Exception) {}
            modelFile.delete()
            throw error
        }
    }

    private fun requireNpuReady() {
        prepareQnnRuntimeLibraries()
        val provider = getProvider()
        val providerLibraryReady = provider.isLibraryReady()
        val socModel = Build.SOC_MODEL.orEmpty()
        val hexagonArch = QualcommNpuRuntimePolicy.hexagonArch(socModel)
        val deviceSupported = hexagonArch == QnnRuntimeArchive.HEXAGON_ARCH
        val missing = QnnRuntimeImporter.missingRuntimeItems(context)
        check(
            QualcommNpuRuntimePolicy.isReady(
                deviceSupported = deviceSupported,
                providerLibraryReady = providerLibraryReady,
                hexagonArch = hexagonArch,
                missingLibraries = missing,
            ),
        ) {
            when {
                hexagonArch == null -> "unsupported SoC for the bundled QNN runtime: $socModel"
                !providerLibraryReady -> "LiteRT Qualcomm compiler/dispatch plugin is not ready"
                else -> "Qualcomm QAIRT runtime is incomplete: ${missing.joinToString()}"
            }
        }
        check(getEnvironment().getAvailableAccelerators().contains(Accelerator.NPU)) {
            "LiteRT did not expose the NPU accelerator after runtime initialization"
        }
    }

    private fun gpuPluginPackaged(): Boolean {
        return "libLiteRtClGlAccelerator.so" in nativeLibraryNames()
    }

    private fun evictExcessSessions() {
        while (modelSessions.size > MAX_CACHED_MODEL_SESSIONS) {
            val iterator = modelSessions.entries.iterator()
            if (!iterator.hasNext()) return
            val eldest = iterator.next()
            iterator.remove()
            eldest.value.close()
        }
    }

    private class TensorGraphSignatureBuffers(
        val inputBuffers: Map<String, TensorBuffer>,
        val outputBuffers: Map<String, TensorBuffer>,
        val outputSpecs: Map<String, Pair<LiteRTWireDType, List<Int>>>,
    ) : AutoCloseable {
        override fun close() {
            inputBuffers.values.forEach { try { it.close() } catch (_: Exception) {} }
            outputBuffers.values.forEach { try { it.close() } catch (_: Exception) {} }
        }
    }

    private class TensorGraphSession(
        val modelFile: File,
        val model: CompiledModel,
        val modelDigest: String,
        val signatures: LinkedHashMap<String, TensorGraphSignatureBuffers> =
            LinkedHashMap(4, 0.75f, true),
    ) : AutoCloseable {
        override fun close() {
            signatures.values.forEach { try { it.close() } catch (_: Exception) {} }
            signatures.clear()
            try { model.close() } catch (_: Exception) {}
            // The content-addressed model file belongs to the bounded shared cache.
        }
    }

    private class ModelSession(
        val modelFile: File,
        val model: CompiledModel,
        val inputBuffers: List<TensorBuffer>,
        val outputBuffers: List<TensorBuffer>,
        val namedInputBuffers: Map<String, TensorBuffer> = emptyMap(),
        val namedOutputBuffers: Map<String, TensorBuffer> = emptyMap(),
        val outputSpecs: Map<String, Pair<LiteRTWireDType, List<Int>>> = emptyMap(),
        val modelDigest: String? = null,
        val deleteModelFileOnClose: Boolean = true,
    ) : AutoCloseable {
        override fun close() {
            inputBuffers.forEach { try { it.close() } catch (_: Exception) {} }
            outputBuffers.forEach { try { it.close() } catch (_: Exception) {} }
            try { model.close() } catch (_: Exception) {}
            if (deleteModelFileOnClose) modelFile.delete()
        }
    }

    private fun writeResponse(output: DataOutputStream, status: Int, payload: ByteArray) {
        if (payload.size > MAX_FRAME_BYTES) throw IOException("accelerator response exceeds the frame limit")
        output.writeInt(MAGIC)
        output.writeShort(VERSION)
        output.writeShort(status)
        output.writeInt(payload.size)
        output.write(payload)
        output.flush()
    }

    companion object {
        private const val TAG = "DCM01LiteRTNPU"
        private const val SOCKET_NAME = "dcm01-litert-npu-v1"
        private const val MAGIC = 0x44434E31
        private const val VERSION = 1
        private const val OP_PROBE = 1
        private const val OP_RUN = 2
        private const val OP_THERMAL = 3
        private const val OP_RUN_GPU = 4
        private const val OP_RUN_CPU = 5
        private const val OP_RUN_NPU_PROFILE = 6
        private const val OP_RUN_TENSORS = 7
        private const val OP_RUN_TENSORS_GPU = 8
        private const val OP_RUN_TENSORS_CPU = 9
        private const val OP_RUN_TENSORS_NPU_PROFILE = 10
        private const val OP_RUN_TENSORS_REF = 11
        private const val OP_RUN_TENSORS_GPU_REF = 12
        private const val OP_RUN_TENSORS_CPU_REF = 13
        private const val OP_RUN_TENSORS_NPU_PROFILE_REF = 14
        private const val MAX_MODEL_BYTES = 8 * 1024 * 1024
        private const val MAX_TENSOR_ELEMENTS = 1_048_576
        private const val MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8
        private const val THERMAL_FORECAST_SECONDS = 30
        private const val THERMAL_SAMPLE_INTERVAL_MS = 10_000L
        private const val MAX_CACHED_MODEL_SESSIONS = 3
        private const val MAX_CACHED_TENSOR_GRAPH_SESSIONS = 3
        private const val MAX_CACHED_TENSOR_SIGNATURES = 8
        private const val MAX_CACHED_MODEL_FILES = 3
        private const val LITERT_VERSION = "2.3.2"
    }
}
