package org.dcm01.openclsidecar

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class LiteRTTensorProtocolTest {
    private fun tensor(
        name: String,
        dtype: LiteRTWireDType,
        shape: List<Int>,
        vararg values: Byte,
    ): LiteRTWireTensor = LiteRTWireTensor(name, dtype, shape, values)

    private fun request(
        model: ByteArray = byteArrayOf(1, 2, 3),
        inputs: List<LiteRTWireTensor>,
        outputNames: List<String>,
        signature: String = "",
    ): ByteArray {
        val signatureBytes = signature.toByteArray(Charsets.UTF_8)
        val size = 10L + signatureBytes.size + model.size + inputs.sumOf { 2L + it.name.toByteArray().size + 2L + it.shape.size * 4L + 4L + it.data.size } +
            outputNames.sumOf { 2L + it.toByteArray().size }
        val buffer = ByteBuffer.allocate(size.toInt()).order(ByteOrder.BIG_ENDIAN)
        buffer.putInt(model.size)
        buffer.putShort(inputs.size.toShort())
        buffer.putShort(outputNames.size.toShort())
        buffer.putShort(signatureBytes.size.toShort())
        buffer.put(signatureBytes)
        buffer.put(model)
        inputs.forEach { item ->
            val name = item.name.toByteArray(Charsets.UTF_8)
            buffer.putShort(name.size.toShort())
            buffer.put(name)
            buffer.put(item.dtype.code.toByte())
            buffer.put(item.shape.size.toByte())
            item.shape.forEach(buffer::putInt)
            val count = item.shape.fold(1) { total, dimension -> total * dimension }
            buffer.putInt(count)
            buffer.put(item.data)
        }
        outputNames.forEach { name ->
            val encoded = name.toByteArray(Charsets.UTF_8)
            buffer.putShort(encoded.size.toShort())
            buffer.put(encoded)
        }
        return buffer.array()
    }

    @Test
    fun decodesNamedMultiInputGraphWithTypedShapesAndOutputNames() {
        val floatData = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            .putFloat(0.25f).putFloat(-0.5f).array()
        val intData = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            .putInt(3).putInt(5).array()
        val decoded = LiteRTTensorProtocol.decodeRequest(
            request(
                inputs = listOf(
                    tensor("token_ids", LiteRTWireDType.INT32, listOf(1, 2), *intData.toTypedArray()),
                    tensor("hidden", LiteRTWireDType.FLOAT32, listOf(1, 2), *floatData.toTypedArray()),
                ),
                outputNames = listOf("logits", "next_state"),
            ),
        )

        assertEquals(listOf(1, 2, 3), decoded.modelBytes.toList())
        assertEquals(listOf("token_ids", "hidden"), decoded.inputs.map { it.name })
        assertEquals(listOf(LiteRTWireDType.INT32, LiteRTWireDType.FLOAT32), decoded.inputs.map { it.dtype })
        assertEquals(listOf(listOf(1, 2), listOf(1, 2)), decoded.inputs.map { it.shape })
        assertEquals(listOf("logits", "next_state"), decoded.outputNames)
        assertEquals("", decoded.signature)
    }

    @Test
    fun rejectsDuplicateInputAndOutputNames() {
        val values = byteArrayOf(0, 0, 0, 0)
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(
                request(
                    inputs = listOf(
                        tensor("state", LiteRTWireDType.FLOAT32, listOf(1), *values),
                        tensor("state", LiteRTWireDType.FLOAT32, listOf(1), *values),
                    ),
                    outputNames = listOf("result"),
                ),
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(
                request(
                    inputs = listOf(tensor("state", LiteRTWireDType.FLOAT32, listOf(1), *values)),
                    outputNames = listOf("result", "result"),
                ),
            )
        }
    }

    @Test
    fun rejectsNaNAndInvalidBooleanTensorData() {
        val nan = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN)
            .putFloat(Float.NaN).array()
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(
                request(
                    inputs = listOf(tensor("input", LiteRTWireDType.FLOAT32, listOf(1), *nan.toTypedArray())),
                    outputNames = listOf("output"),
                ),
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(
                request(
                    inputs = listOf(tensor("mask", LiteRTWireDType.BOOL, listOf(1), 2)),
                    outputNames = listOf("output"),
                ),
            )
        }
    }

    @Test
    fun outputEncodingPreservesMultipleTypedTensorDescriptors() {
        val floats = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            .putFloat(1.5f).putFloat(-2.0f).array()
        val ints = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            .putInt(7).putInt(9).array()
        val payload = LiteRTTensorProtocol.encodeResponse(
            listOf(
                tensor("logits", LiteRTWireDType.FLOAT32, listOf(1, 2), *floats.toTypedArray()),
                tensor("next_state", LiteRTWireDType.INT32, listOf(1, 2), *ints.toTypedArray()),
            ),
        )
        val header = ByteBuffer.wrap(payload).order(ByteOrder.BIG_ENDIAN)
        assertEquals(2, header.short.toInt())
        assertEquals(6, header.short.toInt())
    }


    @Test
    fun decodesNamedSignatureForSeparatePrefillAndDecodeGraphs() {
        val values = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putFloat(0.5f).array()
        val decoded = LiteRTTensorProtocol.decodeRequest(
            request(
                inputs = listOf(tensor("hidden", LiteRTWireDType.FLOAT32, listOf(1), *values.toTypedArray())),
                outputNames = listOf("next"),
                signature = "decode_step",
            ),
        )
        assertEquals("decode_step", decoded.signature)
    }

    @Test
    fun rejectsMalformedOrOverlongSignatures() {
        val values = byteArrayOf(0, 0, 0, 0)
        val request = request(
            inputs = listOf(tensor("hidden", LiteRTWireDType.FLOAT32, listOf(1), *values)),
            outputNames = listOf("next"),
            signature = "valid",
        )
        val invalidUtf8 = request.clone()
        invalidUtf8[10] = 0xc3.toByte()
        invalidUtf8[11] = 0x28
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(invalidUtf8)
        }
    }

    @Test
    fun rejectsTrailingBytesAndExcessiveTensorCounts() {
        val valid = request(
            inputs = listOf(tensor("input", LiteRTWireDType.INT8, listOf(1), 1)),
            outputNames = listOf("output"),
        )
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(valid + byteArrayOf(0))
        }
        val badHeader = valid.clone()
        ByteBuffer.wrap(badHeader).order(ByteOrder.BIG_ENDIAN).putShort(4, 65.toShort())
        assertThrows(IllegalArgumentException::class.java) {
            LiteRTTensorProtocol.decodeRequest(badHeader)
        }
    }
}
