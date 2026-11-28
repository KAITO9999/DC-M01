package org.dcm01.openclsidecar

import android.app.Activity
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

class MainActivity : Activity() {
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val socModel = Build.SOC_MODEL.ifBlank { "unknown" }
        val hexagonArch = QualcommNpuRuntimePolicy.hexagonArch(socModel)
        val missing = QnnRuntimeImporter.missingRuntimeItems(this)
        val npuStatus = if (QnnRuntimeImporter.hasCompleteRuntime(this)) {
            "QAIRT ${QnnRuntimeArchive.QAIRT_VERSION} runtime imported"
        } else {
            "QAIRT runtime not imported; ${missing.size} runtime items missing"
        }

        status = TextView(this).apply {
            text = "Device: ${Build.MODEL}\n"
                .plus("SoC: $socModel / Hexagon: ${hexagonArch ?: "unsupported"}\n")
                .plus("NPU: $npuStatus\n")
                .plus("LiteRT GPU plugin: bundled in this APK\n")
                .plus("CPU: available\n")
                .plus("Import the Qualcomm SDK runtime before starting NPU inference.")
            textSize = 16f
            setPadding(24, 24, 24, 24)
        }

        val importRuntime = Button(this).apply {
            text = "Import Qualcomm QAIRT v81 runtime ZIP"
            setOnClickListener {
                if (hexagonArch != QnnRuntimeArchive.HEXAGON_ARCH) {
                    status.text = "Unsupported SoC for this runtime bundle: $socModel"
                    return@setOnClickListener
                }
                stopService(Intent(this@MainActivity, OpenClSidecarService::class.java))
                val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    putExtra(
                        Intent.EXTRA_MIME_TYPES,
                        arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream"),
                    )
                }
                startActivityForResult(picker, REQUEST_IMPORT_QAIRT)
            }
        }

        val start = Button(this).apply {
            text = "Start local GPU / NPU service"
            setOnClickListener {
                val service = Intent(this@MainActivity, OpenClSidecarService::class.java)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    startForegroundService(service)
                } else {
                    startService(service)
                }
                status.text = "Starting local accelerator endpoints. The foreground notification remains visible while active."
            }
        }

        val stop = Button(this).apply {
            text = "Stop accelerator service"
            setOnClickListener {
                stopService(Intent(this@MainActivity, OpenClSidecarService::class.java))
                status.text = "Stop requested."
            }
        }

        val instructions = TextView(this).apply {
            text = "NPU: this APK contains LiteRT 2.3.2 and the Qualcomm compiler/dispatch plugin. "
                .plus("The Qualcomm QAIRT SDK runtime is separate. Review and accept Qualcomm's applicable SDK terms yourself, then download QAIRT 2.50.0.260828. ")
                .plus("For a faster import, create a minimal archive in Termux with: python scripts/prepare_qualcomm_npu_runtime.py --qairt-archive /path/to/QAIRT.zip --output /path/to/dcm01-qairt-v81-runtime.zip --accept-qualcomm-license. ")
                .plus("Select that minimal ZIP above (the full SDK ZIP is not accepted). Only the five SM8850 / Hexagon-v81 QNN HTP libraries are copied into this app's private storage; the archive is not uploaded. If replacing a runtime after an NPU run, force-stop this app first.\n\n")
                .plus("Inference: NPU, GPU and CPU are explicit requests. A failed NPU request is not silently retried on another backend. ")
                .plus("The NPU accelerator is requested explicitly, but LiteRT 2.3.2 may add CPU support for partially compiled graphs. A successful run does not prove every operator ran on HTP; use Qualcomm OPTRACE for placement evidence. No separate retry is made on GPU or CPU.\n\n")
                .plus("Security: both local sockets accept only the installed Termux application's UID. No TCP listener, shell, arbitrary file path or caller-supplied kernel is exposed.")
            textSize = 14f
            setPadding(24, 24, 24, 24)
        }

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(status)
            addView(importRuntime)
            addView(start)
            addView(stop)
            addView(instructions)
        }
        setContentView(ScrollView(this).apply { addView(layout) })
    }

    @Deprecated("Uses the platform document picker for API 31+ compatibility.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_IMPORT_QAIRT) return
        if (resultCode != RESULT_OK) {
            status.text = "QAIRT runtime import cancelled."
            return
        }
        val uri = data?.data
        if (uri == null) {
            status.text = "No SDK archive was selected."
            return
        }

        status.text = "Validating and importing the Qualcomm QAIRT archive..."
        Thread({
            try {
                val manifest = QnnRuntimeImporter.importFromUri(this, uri)
                val count = manifest.files.size
                runOnUiThread {
                    status.text = "Imported $count Qualcomm QNN runtime libraries for SM8850 / Hexagon v81.\n"
                        .plus("Start the local service, then run the Termux accelerator probe.")
                }
            } catch (error: Exception) {
                runOnUiThread {
                    status.text = "QAIRT import failed: ${error.message ?: error.javaClass.simpleName}"
                }
            }
        }, "dcm01-qnn-runtime-import").start()
    }

    companion object {
        private const val REQUEST_IMPORT_QAIRT = 4102
    }
}
