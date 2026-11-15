package org.dcm01.openclsidecar

import android.content.Context
import android.net.Uri
import android.os.Build
import java.io.File

internal object QnnRuntimeImporter {
    fun runtimeDirectory(context: Context): File {
        return File(context.filesDir, "npu-runtime/qualcomm-v81")
    }

    fun missingLibraries(context: Context): Set<String> {
        return QnnRuntimeArchive.missingRuntimeLibraries(runtimeDirectory(context))
    }

    fun missingRuntimeItems(context: Context): Set<String> {
        return missingRuntimeItems(runtimeDirectory(context))
    }

    internal fun missingRuntimeItems(directory: File): Set<String> {
        val missing = QnnRuntimeArchive.missingRuntimeLibraries(directory).toMutableSet()
        if (!File(directory, "manifest.properties").isFile) missing += "manifest.properties"
        return missing
    }

    fun hasCompleteRuntime(context: Context): Boolean = missingRuntimeItems(context).isEmpty()

    fun importFromUri(context: Context, uri: Uri): RuntimeImportManifest {
        val arch = QualcommNpuRuntimePolicy.hexagonArch(Build.SOC_MODEL.orEmpty())
        require(arch == QnnRuntimeArchive.HEXAGON_ARCH) {
            "This runtime bundle targets SM8850 / Hexagon v81; detected SOC_MODEL=${Build.SOC_MODEL}"
        }
        val input = context.contentResolver.openInputStream(uri)
            ?: throw IllegalArgumentException("could not open the selected QAIRT SDK archive")
        return QnnRuntimeArchive.importArchive(
            input,
            runtimeDirectory(context),
        )
    }
}
