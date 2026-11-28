package org.dcm01.openclsidecar

import com.google.ai.edge.litert.Accelerator

internal object QualcommNpuRuntimePolicy {
    private val baseJitLibraries = setOf(
        "libQnnHtp.so",
        "libQnnSystem.so",
        "libQnnHtpPrepare.so",
    )

    fun hexagonArch(socModel: String): String? {
        return if ("SM8850" in socModel.uppercase()) "v81" else null
    }

    fun requiredLibraries(hexagonArch: String): Set<String> {
        if (hexagonArch != "v81") return emptySet()
        return baseJitLibraries + setOf(
            "libQnnHtpV81Stub.so",
            "libQnnHtpV81Skel.so",
        )
    }

    fun missingLibraries(hexagonArch: String?, presentLibraries: Set<String>): Set<String> {
        if (hexagonArch == null) return setOf("unsupported Qualcomm SoC")
        val required = requiredLibraries(hexagonArch)
        if (required.isEmpty()) return setOf("unsupported Hexagon architecture: $hexagonArch")
        return required - presentLibraries
    }

    // This describes the caller's requested accelerator, not the final compiled device set.
    // LiteRT 2.3.2 internally adds CPU when NPU is the sole requested accelerator so that
    // partially compiled graphs can execute unsupported subgraphs on CPU.
    fun requestedAcceleratorSet(accelerator: Accelerator): Set<Accelerator> = setOf(accelerator)

    @Deprecated("The name implied a strict execution guarantee; use requestedAcceleratorSet.")
    fun strictAcceleratorSet(accelerator: Accelerator): Set<Accelerator> =
        requestedAcceleratorSet(accelerator)

    fun isReady(
        deviceSupported: Boolean,
        providerLibraryReady: Boolean,
        hexagonArch: String?,
        missingLibraries: Set<String>,
    ): Boolean {
        return deviceSupported &&
            providerLibraryReady &&
            hexagonArch != null &&
            requiredLibraries(hexagonArch).isNotEmpty() &&
            missingLibraries.isEmpty()
    }
}
