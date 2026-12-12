package org.dcm01.openclsidecar

import com.google.ai.edge.litert.Accelerator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class QualcommNpuRuntimePolicyTest {
    @Test
    fun identifiesGalaxyS26PlusSnapdragonHexagonV81() {
        assertEquals("v81", QualcommNpuRuntimePolicy.hexagonArch("SM8850-1-AD"))
    }

    @Test
    fun rejectsOtherSoCsUntilTheirRuntimeBundlesAreAdded() {
        assertEquals(null, QualcommNpuRuntimePolicy.hexagonArch("SM8750"))
        assertEquals(null, QualcommNpuRuntimePolicy.hexagonArch("SM8650"))
        assertEquals(null, QualcommNpuRuntimePolicy.hexagonArch("SM8550"))
        assertEquals(null, QualcommNpuRuntimePolicy.hexagonArch("S5E9965"))
    }

    @Test
    fun requiresAllQnnJitLibrariesBeforeMarkingNpuReady() {
        val required = QualcommNpuRuntimePolicy.requiredLibraries("v81")
        assertEquals(
            setOf(
                "libQnnHtp.so",
                "libQnnSystem.so",
                "libQnnHtpV81Stub.so",
                "libQnnHtpV81Skel.so",
                "libQnnHtpPrepare.so",
            ),
            required,
        )
        assertTrue(
            QualcommNpuRuntimePolicy.isReady(
                deviceSupported = true,
                providerLibraryReady = true,
                hexagonArch = "v81",
                missingLibraries = emptySet(),
            ),
        )
        assertFalse(
            QualcommNpuRuntimePolicy.isReady(
                deviceSupported = true,
                providerLibraryReady = true,
                hexagonArch = "v81",
                missingLibraries = setOf("libQnnHtpV81Skel.so"),
            ),
        )
    }

    @Test
    fun npuRequestNamesOnlyNpuWithoutClaimingFinalPlacement() {
        assertEquals(
            setOf(Accelerator.NPU),
            QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.NPU),
        )
    }

    @Test
    fun unknownSocNeverReportsNpuReady() {
        assertFalse(
            QualcommNpuRuntimePolicy.isReady(
                deviceSupported = true,
                providerLibraryReady = true,
                hexagonArch = null,
                missingLibraries = emptySet(),
            ),
        )
    }
}
