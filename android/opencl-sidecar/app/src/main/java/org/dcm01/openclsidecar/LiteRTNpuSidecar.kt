package org.dcm01.openclsidecar

import android.content.Context
import android.net.LocalServerSocket
import android.net.LocalSocket
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import org.json.JSONObject
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean

internal class LiteRTNpuSidecar(
    private val context: Context,
    private val allowedUid: Int,
) {
    @Volatile private var server: LocalServerSocket? = null
    @Volatile private var worker: Thread? = null
    @Volatile private var environment: Environment? = null
    @Volatile private var npuProvider: BuiltinNpuAcceleratorProvider? = null
    @Volatile private var thermalCache: String? = null
    @Volatile private var thermalCacheAtMs: Long = 0L
    private val running = AtomicBoolean(false)
    private val thermalLock = Any()

    val isRunning: Boolean
        get() = running.get() && worker?.isAlive == true

    fun start() {
        if (!running.compareAndSet(false, true)) return
        worker = Thread({ serve() }, "dcm01-litert-npu-sidecar").also { it.start() }
    }

    fun stop() {
        running.set(false)
        try {
            server?.close()
        } catch (_: IOException) {
        }
        worker?.join(1500)
        worker = null
        server = null
        try {
            environment?.close()
        } catch (error: Exception) {
            Log.w(TAG, "LiteRT environment cleanup failed", error)
        }
        environment = null
        npuProvider = null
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
                writeResponse(output, -1, "invalid NPU request header or frame size".toByteArray())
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
                OP_RUN -> {
                    val result = runModel(payload)
                    writeResponse(output, 0, result)
                }
                OP_THERMAL -> {
                    if (payload.isNotEmpty()) {
                        writeResponse(output, -1, "thermal snapshot operation does not accept a payload".toByteArray())
                        return
                    }
                    writeResponse(output, 0, thermalSnapshot().toByteArray(Charsets.UTF_8))
                }
                else -> writeResponse(output, -1, "operation is not allowlisted".toByteArray())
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
            environment ?: Environment.create(
                context,
                getProvider(),
                emptyMap(),
                true,
            ).also { environment = it }
        }
    }

    private fun probe(): String {
        var deviceSupported = false
        var libraryReady = false
        return try {
            val provider = getProvider()
            deviceSupported = provider.isDeviceSupported()
            libraryReady = provider.isLibraryReady()
            if (!deviceSupported || !libraryReady) {
                return JSONObject()
                    .put("backend", "LiteRT")
                    .put("requested_accelerator", "NPU")
                    .put("npu_device_supported", deviceSupported)
                    .put("npu_library_ready", libraryReady)
                    .put("npu_available", false)
                    .put("available_accelerators", emptyList<String>())
                    .put("runtime", "standalone_litert_compiled_model")
                    .put("cpu_gpu_fallback", false)
                    .put("hardware_execution_fully_confirmed", false)
                    .put("error", if (!deviceSupported) "device is not supported by the bundled NPU provider" else "NPU runtime libraries are not installed in this APK")
                    .toString()
            }
            val accelerators = getEnvironment().getAvailableAccelerators()
            JSONObject()
                .put("backend", "LiteRT")
                .put("requested_accelerator", "NPU")
                .put("npu_device_supported", deviceSupported)
                .put("npu_library_ready", libraryReady)
                .put("npu_available", accelerators.contains(Accelerator.NPU))
                .put("available_accelerators", accelerators.map { it.toString() })
                .put("runtime", "standalone_litert_compiled_model")
                .put("cpu_gpu_fallback", false)
                .put("hardware_execution_fully_confirmed", false)
                .toString()
        } catch (error: Exception) {
            JSONObject()
                .put("backend", "LiteRT")
                .put("requested_accelerator", "NPU")
                .put("npu_device_supported", deviceSupported)
                .put("npu_library_ready", libraryReady)
                .put("npu_available", false)
                .put("available_accelerators", emptyList<String>())
                .put("runtime", "standalone_litert_compiled_model")
                .put("cpu_gpu_fallback", false)
                .put("hardware_execution_fully_confirmed", false)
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

    private fun runModel(payload: ByteArray): ByteArray {
        if (payload.size < 8) throw IllegalArgumentException("NPU inference payload is truncated")
        val header = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        val modelSize = header.int
        val inputCount = header.int
        if (modelSize !in 1..MAX_MODEL_BYTES || inputCount !in 1..MAX_TENSOR_ELEMENTS) {
            throw IllegalArgumentException("NPU model or tensor size is outside the supported bound")
        }
        val expected = 8L + modelSize.toLong() + inputCount.toLong() * Float.SIZE_BYTES
        if (expected != payload.size.toLong()) {
            throw IllegalArgumentException("NPU inference payload size does not match its dimensions")
        }
        val modelBytes = ByteArray(modelSize)
        header.get(modelBytes)
        val inputValues = FloatArray(inputCount) { header.getFloat() }
        if (inputValues.any { !it.isFinite() }) {
            throw IllegalArgumentException("NPU input tensor must contain only finite float32 values")
        }

        val runtime = getEnvironment()
        if (!runtime.getAvailableAccelerators().contains(Accelerator.NPU)) {
            throw IllegalStateException("LiteRT does not expose an NPU backend; vendor runtime libraries may be unavailable")
        }

        val digest = MessageDigest.getInstance("SHA-256").digest(modelBytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        val modelFile = File(context.cacheDir, "dcm01-npu-$digest.tflite")
        if (!modelFile.isFile || modelFile.length() != modelBytes.size.toLong()) {
            modelFile.writeBytes(modelBytes)
        }

        var compiled: CompiledModel? = null
        var inputs: List<com.google.ai.edge.litert.TensorBuffer> = emptyList()
        var outputs: List<com.google.ai.edge.litert.TensorBuffer> = emptyList()
        try {
            compiled = CompiledModel.create(
                modelFile.absolutePath,
                CompiledModel.Options(Accelerator.NPU),
                runtime,
            )
            inputs = compiled.createInputBuffers()
            outputs = compiled.createOutputBuffers()
            if (inputs.size != 1 || outputs.isEmpty()) {
                throw IllegalArgumentException("NPU sidecar currently supports one float32 input tensor and at least one output tensor")
            }
            inputs[0].writeFloat(inputValues)
            compiled.run(inputs, outputs)
            val result = outputs[0].readFloat()
            if (result.size > MAX_TENSOR_ELEMENTS || result.any { !it.isFinite() }) {
                throw IllegalStateException("NPU output tensor is invalid or exceeds the supported bound")
            }
            val response = ByteBuffer.allocate(result.size * Float.SIZE_BYTES)
                .order(ByteOrder.BIG_ENDIAN)
            result.forEach { response.putFloat(it) }
            return response.array()
        } finally {
            inputs.forEach { try { it.close() } catch (_: Exception) {} }
            outputs.forEach { try { it.close() } catch (_: Exception) {} }
            try { compiled?.close() } catch (_: Exception) {}
            modelFile.delete()
        }
    }

    private fun writeResponse(output: DataOutputStream, status: Int, payload: ByteArray) {
        if (payload.size > MAX_FRAME_BYTES) throw IOException("NPU response exceeds the frame limit")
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
        private const val MAX_MODEL_BYTES = 8 * 1024 * 1024
        private const val MAX_TENSOR_ELEMENTS = 1_048_576
        private const val MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8
        private const val THERMAL_FORECAST_SECONDS = 30
        private const val THERMAL_SAMPLE_INTERVAL_MS = 10_000L
    }
}
