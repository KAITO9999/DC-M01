package org.dcm01.openclsidecar

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest

internal enum class LiteRTWireDType(
    val code: Int,
    val elementBytes: Int,
) {
    FLOAT32(1, 4),
    INT32(2, 4),
    INT8(3, 1),
    BOOL(4, 1),
    INT64(5, 8);

    companion object {
        fun fromCode(code: Int): LiteRTWireDType =
            entries.firstOrNull { it.code == code }
                ?: throw IllegalArgumentException("unsupported tensor dtype code: $code")
    }
}

internal data class LiteRTWireTensor(
    val name: String,
    val dtype: LiteRTWireDType,
    val shape: List<Int>,
    val data: ByteArray,
)

internal data class LiteRTTensorGraphRequest(
    val modelBytes: ByteArray,
    val modelSha256: String,
    val modelReference: Boolean,
    val signature: String,
    val inputs: List<LiteRTWireTensor>,
    val outputNames: List<String>,
)

internal object LiteRTTensorProtocol {
    const val MAX_MODEL_BYTES = 8 * 1024 * 1024
    const val MAX_TENSOR_ELEMENTS = 1_048_576
    const val MAX_TENSORS = 64
    const val MAX_NAME_BYTES = 128
    const val MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8

    fun decodeRequest(
        payload: ByteArray,
        modelReference: Boolean = false,
    ): LiteRTTensorGraphRequest {
        require(payload.size in (if (modelReference) 42 else 11)..MAX_FRAME_BYTES) {
            "tensor graph request size is invalid"
        }
        val input = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        val requestedModelSha256 = if (modelReference) {
            val digest = ByteArray(32).also(input::get)
            digest.joinToString("") { "%02x".format(it.toInt() and 0xff) }
        } else {
            null
        }
        val modelSize = input.int
        val inputCount = input.short.toInt() and 0xffff
        val outputCount = input.short.toInt() and 0xffff
        val signatureSize = input.short.toInt() and 0xffff
        require(signatureSize <= MAX_NAME_BYTES) { "tensor graph signature exceeds the 128-byte limit" }
        requireRemaining(input, signatureSize)
        val signatureBytes = ByteArray(signatureSize).also(input::get)
        val signature = decodeUtf8(signatureBytes, "tensor graph signature")
        require(signature.none { it.code < 0x20 || it.code == 0x7f }) {
            "tensor graph signature contains control characters"
        }
        if (modelReference) {
            require(modelSize == 0) { "cached model reference must not include model bytes" }
        } else {
            require(modelSize in 1..MAX_MODEL_BYTES) { "model size is outside the supported bound" }
        }
        require(inputCount in 1..MAX_TENSORS) { "input tensor count must be between 1 and 64" }
        require(outputCount in 1..MAX_TENSORS) { "output tensor count must be between 1 and 64" }
        requireRemaining(input, modelSize)
        val modelBytes = ByteArray(modelSize).also(input::get)
        val modelSha256 = requestedModelSha256 ?: MessageDigest.getInstance("SHA-256")
            .digest(modelBytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

        val inputNames = HashSet<String>()
        val inputs = ArrayList<LiteRTWireTensor>(inputCount)
        var totalInputElements = 0L
        repeat(inputCount) {
            val tensor = readTensor(input)
            require(inputNames.add(tensor.name)) { "input tensor names must be unique" }
            totalInputElements += elementCount(tensor.shape)
            require(totalInputElements <= MAX_TENSOR_ELEMENTS) {
                "total input elements exceed the supported limit"
            }
            inputs += tensor
        }

        val outputNames = ArrayList<String>(outputCount)
        val seenOutputNames = HashSet<String>()
        repeat(outputCount) {
            val name = readName(input)
            require(seenOutputNames.add(name)) { "output tensor names must be unique" }
            outputNames += name
        }
        require(!input.hasRemaining()) { "tensor graph request contains trailing bytes" }
        return LiteRTTensorGraphRequest(modelBytes, modelSha256, modelReference, signature, inputs, outputNames)
    }

    fun encodeResponse(outputs: List<LiteRTWireTensor>): ByteArray {
        require(outputs.isNotEmpty() && outputs.size <= MAX_TENSORS) {
            "output tensor count must be between 1 and 64"
        }
        val names = HashSet<String>()
        var totalElements = 0L
        var totalBytes = 2L
        outputs.forEach { tensor ->
            val nameBytes = validateName(tensor.name)
            require(names.add(tensor.name)) { "output tensor names must be unique" }
            val count = elementCount(tensor.shape)
            totalElements += count
            require(totalElements <= MAX_TENSOR_ELEMENTS) {
                "total output elements exceed the supported limit"
            }
            val expectedBytes = count * tensor.dtype.elementBytes
            require(tensor.data.size.toLong() == expectedBytes.toLong()) {
                "output tensor byte length does not match its shape and dtype"
            }
            validateData(tensor.dtype, tensor.data, count)
            totalBytes += 2L + nameBytes.size + 2L + tensor.shape.size * 4L + 4L + expectedBytes
        }
        require(totalBytes <= MAX_FRAME_BYTES) { "tensor graph response exceeds the frame limit" }

        val response = ByteBuffer.allocate(totalBytes.toInt()).order(ByteOrder.BIG_ENDIAN)
        response.putShort(outputs.size.toShort())
        outputs.forEach { tensor ->
            val nameBytes = validateName(tensor.name)
            response.putShort(nameBytes.size.toShort())
            response.put(nameBytes)
            response.put(tensor.dtype.code.toByte())
            response.put(tensor.shape.size.toByte())
            tensor.shape.forEach(response::putInt)
            response.putInt(elementCount(tensor.shape))
            response.put(tensor.data)
        }
        return response.array()
    }

    private fun readTensor(input: ByteBuffer): LiteRTWireTensor {
        val name = readName(input)
        requireRemaining(input, 2)
        val dtype = LiteRTWireDType.fromCode(input.get().toInt() and 0xff)
        val rank = input.get().toInt() and 0xff
        require(rank <= 8) { "tensor rank must not exceed eight dimensions" }
        requireRemaining(input, rank * 4 + 4)
        val shape = List(rank) {
            val dimension = input.int
            require(dimension > 0) { "tensor shape dimensions must be positive" }
            dimension
        }
        val count = input.int
        val expectedCount = elementCount(shape)
        require(count == expectedCount) { "tensor element count does not match its shape" }
        val byteCount = count.toLong() * dtype.elementBytes
        require(byteCount <= MAX_FRAME_BYTES && byteCount <= input.remaining()) {
            "tensor data is truncated or exceeds the frame limit"
        }
        val data = ByteArray(byteCount.toInt()).also(input::get)
        validateData(dtype, data, count)
        return LiteRTWireTensor(name, dtype, shape, data)
    }

    private fun readName(input: ByteBuffer): String {
        requireRemaining(input, 2)
        val size = input.short.toInt() and 0xffff
        require(size in 1..MAX_NAME_BYTES) { "tensor name length is invalid" }
        requireRemaining(input, size)
        val bytes = ByteArray(size).also(input::get)
        val name = decodeUtf8(bytes, "tensor name")
        validateName(name)
        return name
    }


    private fun decodeUtf8(bytes: ByteArray, label: String): String {
        val decoder = Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
        return try {
            decoder.decode(ByteBuffer.wrap(bytes)).toString()
        } catch (error: Exception) {
            throw IllegalArgumentException("$label is not valid UTF-8", error)
        }
    }

    private fun validateName(name: String): ByteArray {
        require(name.isNotEmpty()) { "tensor name must not be empty" }
        require(name.none { it.code < 0x20 || it.code == 0x7f }) {
            "tensor name contains control characters"
        }
        val bytes = name.toByteArray(Charsets.UTF_8)
        require(bytes.size <= MAX_NAME_BYTES) { "tensor name exceeds the 128-byte limit" }
        return bytes
    }

    private fun elementCount(shape: List<Int>): Int {
        require(shape.size <= 8) { "tensor rank must not exceed eight dimensions" }
        var count = 1L
        shape.forEach { dimension ->
            require(dimension > 0) { "tensor shape dimensions must be positive" }
            count *= dimension.toLong()
            require(count <= MAX_TENSOR_ELEMENTS) { "tensor shape exceeds the supported element limit" }
        }
        return count.toInt()
    }

    private fun validateData(dtype: LiteRTWireDType, data: ByteArray, count: Int) {
        require(data.size.toLong() == count.toLong() * dtype.elementBytes) {
            "tensor byte length does not match its dtype and shape"
        }
        when (dtype) {
            LiteRTWireDType.FLOAT32 -> {
                val values = ByteBuffer.wrap(data).order(ByteOrder.BIG_ENDIAN)
                repeat(count) {
                    require(values.float.isFinite()) { "float32 tensor must contain only finite values" }
                }
            }
            LiteRTWireDType.BOOL -> require(data.all { it == 0.toByte() || it == 1.toByte() }) {
                "bool tensor contains a value other than zero or one"
            }
            else -> Unit
        }
    }

    private fun requireRemaining(input: ByteBuffer, bytes: Int) {
        require(bytes >= 0 && input.remaining() >= bytes) { "tensor graph request is truncated" }
    }
}
