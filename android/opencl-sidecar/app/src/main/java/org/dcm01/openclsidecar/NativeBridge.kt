package org.dcm01.openclsidecar

internal class NativeBridge {
    external fun nativeRunServer(allowedUid: Int): Int
    external fun nativeStopServer()

    companion object {
        init {
            System.loadLibrary("dcm_opencl_sidecar")
        }
    }
}
