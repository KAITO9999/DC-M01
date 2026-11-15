package org.dcm01.openclsidecar

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log

class OpenClSidecarService : Service() {
    private val bridge = NativeBridge()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var serverThread: Thread? = null
    private var npuSidecar: LiteRTNpuSidecar? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (serverThread?.isAlive == true || npuSidecar?.isRunning == true) {
            return START_NOT_STICKY
        }

        startForeground(NOTIFICATION_ID, buildNotification())
        val termuxUid = try {
            @Suppress("DEPRECATION")
            packageManager.getApplicationInfo("com.termux", PackageManager.GET_META_DATA).uid
        } catch (error: PackageManager.NameNotFoundException) {
            Log.e(TAG, "Termux is not installed; refusing to expose the sidecar", error)
            stopSelf(startId)
            return START_NOT_STICKY
        }

        npuSidecar = LiteRTNpuSidecar(this, termuxUid, bridge).also { it.start() }
        serverThread = Thread({
            val result = bridge.nativeRunServer(termuxUid)
            Log.i(TAG, "OpenCL GPU sidecar stopped with native status=$result")
            mainHandler.post {
                if (npuSidecar?.isRunning != true) stopSelf()
            }
        }, "dcm01-opencl-sidecar")
        serverThread?.start()
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        bridge.nativeStopServer()
        npuSidecar?.stop()
        npuSidecar = null
        serverThread?.join(1500)
        serverThread = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun buildNotification(): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "DC-M01 Local Accelerators", NotificationManager.IMPORTANCE_LOW),
            )
        }
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("DC-M01 Local Accelerators")
            .setContentText("OpenCL GPU and LiteRT NPU endpoints are restricted to the Termux UID")
            .setSmallIcon(android.R.drawable.stat_sys_upload_done)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
    }

    companion object {
        private const val TAG = "DCM01Accelerators"
        private const val CHANNEL_ID = "dcm01-local-accelerators"
        private const val NOTIFICATION_ID = 4101
    }
}
