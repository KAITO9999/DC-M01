package org.dcm01.openclsidecar

import android.app.Activity
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

class MainActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val status = TextView(this).apply {
            text = "SoC: ${Build.SOC_MODEL.ifBlank { "unknown" }}\n"
                .plus("Hardware: ${Build.HARDWARE}\n")
                .plus("Local accelerator service is stopped. Start it before connecting from Termux.")
            textSize = 16f
            setPadding(24, 24, 24, 24)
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
                status.text = "Starting local accelerator endpoints. The notification remains visible while active."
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
            text = "Security: both abstract local sockets accept only the installed Termux application's UID. "
                .plus("OpenCL exposes only probe, vector-add and bounded matrix-multiply. ")
                .plus("LiteRT accepts a bounded TFLite model and one float32 input tensor, requests NPU only, and has no CPU/GPU fallback. ")
                .plus("No TCP listener, shell, arbitrary file path or caller-supplied kernel is exposed.")
            textSize = 14f
            setPadding(24, 24, 24, 24)
        }
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(status)
            addView(start)
            addView(stop)
            addView(instructions)
        }
        setContentView(layout)
    }
}
