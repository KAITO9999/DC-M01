package org.dcm01.openclsidecar

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class QnnRuntimeArchiveTest {
    private fun fakeElf(machine: Int, elfClass: Int? = null): ByteArray {
        return ByteArray(64).apply {
            this[0] = 0x7f
            this[1] = 0x45
            this[2] = 0x4c
            this[3] = 0x46
            this[4] = (elfClass ?: if (machine == QnnRuntimeArchive.ELF_MACHINE_HEXAGON) 1 else 2).toByte()
            this[5] = 1
            this[6] = 1
            this[16] = 3
            this[18] = (machine and 0xff).toByte()
            this[19] = ((machine shr 8) and 0xff).toByte()
        }
    }

    private fun createArchive(
        entries: Map<String, ByteArray>,
    ): ByteArray {
        val bytes = ByteArrayOutputStream()
        ZipOutputStream(bytes).use { zip ->
            entries.forEach { (name, payload) ->
                zip.putNextEntry(ZipEntry(name))
                zip.write(payload)
                zip.closeEntry()
            }
        }
        return bytes.toByteArray()
    }

    private fun validEntries(): Map<String, ByteArray> {
        return QnnRuntimeArchive.REQUIRED_ARCHIVE_PATHS.mapValues { (relativePath, machine) ->
            fakeElf(machine)
        }.mapKeys { (relativePath, _) ->
            "qairt/${QnnRuntimeArchive.QAIRT_VERSION}/$relativePath"
        }
    }

    @Test
    fun importsOnlyTheFiveRequiredSm8850RuntimeLibraries() {
        val entries = validEntries()
        val archive = createArchive(entries)
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            val manifest = QnnRuntimeArchive.importArchive(
                ByteArrayInputStream(archive),
                target,
            )

            assertEquals("SM8850", manifest.socModel)
            assertEquals("v81", manifest.hexagonArch)
            assertEquals(QnnRuntimeArchive.QAIRT_VERSION, manifest.qairtVersion)
            assertEquals(5, manifest.files.size)
            QnnRuntimeArchive.REQUIRED_ARCHIVE_PATHS.keys.forEach { relativePath ->
                assertTrue(File(target, File(relativePath).name).isFile)
            }
            val manifestFile = File(target, "manifest.properties")
            assertTrue(manifestFile.isFile)
            assertTrue(manifestFile.readText().contains("qairt_version=${QnnRuntimeArchive.QAIRT_VERSION}"))
            assertTrue(manifestFile.readText().contains("file.0.sha256="))
            assertTrue(QnnRuntimeArchive.missingRuntimeLibraries(target).isEmpty())
            assertTrue(QnnRuntimeImporter.missingRuntimeItems(target).isEmpty())
        } finally {
            target.deleteRecursively()
        }
    }

    @Test
    fun rejectsAnArchiveWithMissingRuntimeLibrariesWithoutReplacingExistingRuntime() {
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            File(target, "previous-runtime.marker").writeText("keep")
            val entries = validEntries().toMutableMap()
            entries.remove(entries.keys.first())
            val archive = createArchive(entries)

            try {
                QnnRuntimeArchive.importArchive(ByteArrayInputStream(archive), target)
                throw AssertionError("expected missing-library failure")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message.orEmpty().contains("missing"))
            }

            assertTrue(File(target, "previous-runtime.marker").isFile)
            assertFalse(File(target, "libQnnHtp.so").exists())
            assertTrue(QnnRuntimeArchive.missingRuntimeLibraries(target).isNotEmpty())
            assertTrue(QnnRuntimeImporter.missingRuntimeItems(target).contains("manifest.properties"))
        } finally {
            target.deleteRecursively()
        }
    }

    @Test
    fun rejectsAHexagonSkeletonWithTheWrongElfClass() {
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            val entries = validEntries().toMutableMap()
            val path = entries.keys.first { it.endsWith("libQnnHtpV81Skel.so") }
            entries[path] = fakeElf(QnnRuntimeArchive.ELF_MACHINE_HEXAGON, elfClass = 2)
            try {
                QnnRuntimeArchive.importArchive(
                    ByteArrayInputStream(createArchive(entries)),
                    target,
                )
                throw AssertionError("expected ELF class mismatch")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message.orEmpty().contains("32-bit"))
            }
            assertFalse(target.listFiles().orEmpty().any { it.name.startsWith("libQnn") })
        } finally {
            target.deleteRecursively()
        }
    }

    @Test
    fun rejectsExtraEntriesOutsideTheMinimalRuntimeBundle() {
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            val entries = validEntries().toMutableMap()
            entries["qairt/${QnnRuntimeArchive.QAIRT_VERSION}/unexpected.txt"] = byteArrayOf(1)
            try {
                QnnRuntimeArchive.importArchive(
                    ByteArrayInputStream(createArchive(entries)),
                    target,
                )
                throw AssertionError("expected extra-entry rejection")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message.orEmpty().contains("exactly the five"))
            }
            assertFalse(target.listFiles().orEmpty().any { it.name.startsWith("libQnn") })
        } finally {
            target.deleteRecursively()
        }
    }

    @Test
    fun rejectsAnArchiveForAnotherQairtVersion() {
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            val entries = validEntries().mapKeys { (name, _) ->
                name.replace(QnnRuntimeArchive.QAIRT_VERSION, "2.47.0.260601")
            }
            try {
                QnnRuntimeArchive.importArchive(
                    ByteArrayInputStream(createArchive(entries)),
                    target,
                )
                throw AssertionError("expected version mismatch")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message.orEmpty().contains(QnnRuntimeArchive.QAIRT_VERSION))
            }
            assertFalse(target.listFiles().orEmpty().any { it.name.startsWith("libQnn") })
        } finally {
            target.deleteRecursively()
        }
    }

    @Test
    fun rejectsAnAarch64LibraryWithTheWrongElfMachine() {
        val target = Files.createTempDirectory("dcm01-qnn-target-").toFile()
        try {
            val entries = validEntries().toMutableMap()
            val path = entries.keys.first { it.endsWith("libQnnHtp.so") }
            entries[path] = fakeElf(62)
            try {
                QnnRuntimeArchive.importArchive(
                    ByteArrayInputStream(createArchive(entries)),
                    target,
                )
                throw AssertionError("expected ELF machine mismatch")
            } catch (expected: IllegalArgumentException) {
                assertTrue(expected.message.orEmpty().contains("ELF machine"))
            }
            assertFalse(target.listFiles().orEmpty().any { it.name.startsWith("libQnn") })
        } finally {
            target.deleteRecursively()
        }
    }
}
