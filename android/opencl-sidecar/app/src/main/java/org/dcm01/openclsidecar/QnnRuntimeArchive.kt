package org.dcm01.openclsidecar

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import java.util.UUID
import java.util.zip.ZipInputStream

internal data class RuntimeLibraryManifest(
    val name: String,
    val source: String,
    val sizeBytes: Long,
    val sha256: String,
    val elfMachine: Int,
)

internal data class RuntimeImportManifest(
    val runtime: String,
    val socModel: String,
    val hexagonArch: String,
    val qairtVersion: String,
    val litertNpuRuntimeVersion: String,
    val files: List<RuntimeLibraryManifest>,
)

internal object QnnRuntimeArchive {
    const val QAIRT_VERSION = "2.50.0.260828"
    const val LITERT_VERSION = "2.3.2"
    const val SOC_MODEL = "SM8850"
    const val HEXAGON_ARCH = "v81"

    const val ELF_MACHINE_AARCH64 = 183
    const val ELF_MACHINE_HEXAGON = 164

    val REQUIRED_ARCHIVE_PATHS: Map<String, Int> = linkedMapOf(
        "lib/aarch64-android/libQnnHtp.so" to ELF_MACHINE_AARCH64,
        "lib/aarch64-android/libQnnSystem.so" to ELF_MACHINE_AARCH64,
        "lib/aarch64-android/libQnnHtpV81Stub.so" to ELF_MACHINE_AARCH64,
        "lib/aarch64-android/libQnnHtpPrepare.so" to ELF_MACHINE_AARCH64,
        "lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so" to ELF_MACHINE_HEXAGON,
    )

    private const val MAX_LIBRARY_BYTES = 256L * 1024L * 1024L
    private const val MAX_TOTAL_EXTRACTED_BYTES = 512L * 1024L * 1024L

    fun importArchive(input: InputStream, targetDirectory: File): RuntimeImportManifest {
        val target = targetDirectory.canonicalFile
        val parent = target.parentFile
            ?: throw IllegalArgumentException("runtime target must have a parent directory")
        if (!parent.exists() && !parent.mkdirs()) {
            throw IllegalArgumentException("could not create private runtime directory")
        }

        val staging = File(parent, ".${target.name}.import-${UUID.randomUUID()}")
        if (!staging.mkdir()) {
            throw IllegalArgumentException("could not create temporary runtime directory")
        }

        try {
            val extracted = linkedMapOf<String, File>()
            var totalBytes = 0L
            var entryCount = 0
            ZipInputStream(BufferedInputStream(input)).use { zip ->
                while (true) {
                    val entry = zip.nextEntry ?: break
                    entryCount += 1
                    require(entryCount <= REQUIRED_ARCHIVE_PATHS.size && !entry.isDirectory) {
                        "runtime bundle must contain exactly the five required library files"
                    }
                    val normalizedName = entry.name.replace('\\', '/')
                    val versionPrefix = "qairt/$QAIRT_VERSION/"
                    val relativePath = REQUIRED_ARCHIVE_PATHS.keys.firstOrNull { required ->
                        normalizedName == versionPrefix + required
                    }
                    require(relativePath != null) {
                        "unexpected QAIRT runtime bundle entry; expected QAIRT $QAIRT_VERSION: $normalizedName"
                    }
                    require(relativePath !in extracted) {
                        "duplicate QAIRT runtime entry for $relativePath"
                    }
                    val destination = File(staging, File(relativePath).name)
                    val copied = copyBounded(zip, destination, MAX_LIBRARY_BYTES)
                    totalBytes += copied
                    require(totalBytes <= MAX_TOTAL_EXTRACTED_BYTES) {
                        "QAIRT runtime archive exceeds the extraction size limit"
                    }
                    val expectedMachine = REQUIRED_ARCHIVE_PATHS.getValue(relativePath)
                    val actualMachine = readElfMachine(destination, expectedMachine)
                    require(actualMachine == expectedMachine) {
                        val expectedName = if (expectedMachine == ELF_MACHINE_AARCH64) {
                            "AArch64"
                        } else {
                            "Hexagon"
                        }
                        "${destination.name} ELF machine $actualMachine does not match $expectedName ($expectedMachine)"
                    }
                    extracted[relativePath] = destination
                    zip.closeEntry()
                }
            }

            val missing = REQUIRED_ARCHIVE_PATHS.keys - extracted.keys
            require(missing.isEmpty()) {
                "QAIRT $QAIRT_VERSION archive is missing required runtime libraries: ${missing.joinToString()}"
            }
            require(entryCount == REQUIRED_ARCHIVE_PATHS.size) {
                "runtime bundle must contain exactly the five required library files"
            }

            val manifest = RuntimeImportManifest(
                runtime = "qualcomm-qnn-htp",
                socModel = SOC_MODEL,
                hexagonArch = HEXAGON_ARCH,
                qairtVersion = QAIRT_VERSION,
                litertNpuRuntimeVersion = LITERT_VERSION,
                files = REQUIRED_ARCHIVE_PATHS.map { (relativePath, machine) ->
                    val file = extracted.getValue(relativePath)
                    RuntimeLibraryManifest(
                        name = file.name,
                        source = relativePath,
                        sizeBytes = file.length(),
                        sha256 = sha256(file),
                        elfMachine = machine,
                    )
                },
            )
            File(staging, "manifest.properties").writeText(manifestProperties(manifest))

            val backup = File(parent, ".${target.name}.previous")
            if (backup.exists() && !backup.deleteRecursively()) {
                throw IllegalArgumentException("could not clear previous runtime backup")
            }
            val hadPrevious = target.exists()
            if (hadPrevious && !target.renameTo(backup)) {
                throw IllegalArgumentException("could not preserve the previous runtime bundle")
            }
            if (!staging.renameTo(target)) {
                if (hadPrevious) backup.renameTo(target)
                throw IllegalArgumentException("could not activate the new runtime bundle")
            }
            if (backup.exists()) backup.deleteRecursively()
            return manifest
        } catch (error: Exception) {
            staging.deleteRecursively()
            throw error
        }
    }

    fun missingRuntimeLibraries(runtimeDirectory: File): Set<String> {
        val present = runtimeDirectory.listFiles()
            .orEmpty()
            .filter { it.isFile }
            .map { it.name }
            .toSet()
        return REQUIRED_ARCHIVE_PATHS.keys
            .map { File(it).name }
            .toSet() - present
    }

    private fun manifestProperties(manifest: RuntimeImportManifest): String = buildString {
        appendLine("runtime=${manifest.runtime}")
        appendLine("soc_model=${manifest.socModel}")
        appendLine("hexagon_arch=${manifest.hexagonArch}")
        appendLine("qairt_version=${manifest.qairtVersion}")
        appendLine("litert_npu_runtime_version=${manifest.litertNpuRuntimeVersion}")
        manifest.files.forEachIndexed { index, file ->
            appendLine("file.$index.name=${file.name}")
            appendLine("file.$index.source=${file.source}")
            appendLine("file.$index.size_bytes=${file.sizeBytes}")
            appendLine("file.$index.sha256=${file.sha256}")
            appendLine("file.$index.elf_machine=${file.elfMachine}")
        }
    }

    private fun copyBounded(input: InputStream, destination: File, limit: Long): Long {
        var copied = 0L
        BufferedOutputStream(destination.outputStream()).use { output ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                copied += count
                require(copied <= limit) {
                    "${destination.name} exceeds the per-library extraction limit"
                }
                output.write(buffer, 0, count)
            }
        }
        require(copied > 0L) { "${destination.name} is empty" }
        return copied
    }

    private fun readElfMachine(file: File, expectedMachine: Int): Int {
        val header = ByteArray(64)
        file.inputStream().use { input ->
            var offset = 0
            while (offset < header.size) {
                val count = input.read(header, offset, header.size - offset)
                require(count > 0) { "${file.name} has a truncated ELF header" }
                offset += count
            }
        }
        require(
            header[0] == 0x7f.toByte() &&
                header[1] == 'E'.code.toByte() &&
                header[2] == 'L'.code.toByte() &&
                header[3] == 'F'.code.toByte(),
        ) { "${file.name} is not an ELF shared library" }
        val expectedClass = if (expectedMachine == ELF_MACHINE_HEXAGON) 1 else 2
        val minimumHeaderSize = if (expectedClass == 1) 52 else 64
        require(header.size >= minimumHeaderSize)
        require(
            header[4] == expectedClass.toByte() &&
                header[5] == 1.toByte() &&
                header[6] == 1.toByte(),
        ) {
            val format = if (expectedClass == 1) "32-bit" else "64-bit"
            "${file.name} must be a valid $format little-endian ELF library"
        }
        val elfType = (header[16].toInt() and 0xff) or
            ((header[17].toInt() and 0xff) shl 8)
        require(elfType == 3) { "${file.name} is not an ELF shared object" }
        return (header[18].toInt() and 0xff) or
            ((header[19].toInt() and 0xff) shl 8)
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
