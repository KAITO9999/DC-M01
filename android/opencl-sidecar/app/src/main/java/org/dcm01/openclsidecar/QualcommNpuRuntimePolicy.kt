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

    // LiteRT 2.3.2 forwards this exact set to native SetHardwareAccelerators.
    // Do not append CPU: an NPU-only request must fail rather than silently fall back.
    fun strictAcceleratorSet(accelerator: Accelerator): Set<Accelerator> = setOf(accelerator)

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
