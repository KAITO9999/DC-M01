import unittest

from src.backend_stack import detect_environment


class EnvironmentMountDetectionTests(unittest.TestCase):
    def test_proot_is_detected_from_mount_metadata_without_env_markers(self):
        env = detect_environment(
            system="Android",
            machine="aarch64",
            sys_platform="android",
            environ={
                "ANDROID_ROOT": "/system",
                "ANDROID_DATA": "/data",
                "TERMUX_VERSION": "0.118.3",
                "PREFIX": "/data/data/com.termux/files/usr",
            },
            mountinfo=(
                "1000002 1 0:1 / /system/etc/ssl rw,relatime "
                "- bind /data/data/com.termux/files/usr/tmp/proot-23603-HMI1rq rw"
            ),
        )
        self.assertTrue(env.is_android)
        self.assertTrue(env.is_proot)
        self.assertEqual(env.execution_layer, "android_proot")

    def test_android_termux_without_proot_mount_is_native(self):
        env = detect_environment(
            system="Android",
            machine="aarch64",
            sys_platform="android",
            environ={
                "ANDROID_ROOT": "/system",
                "ANDROID_DATA": "/data",
                "TERMUX_VERSION": "0.118.3",
            },
            mountinfo="1000002 1 0:1 / /dev/null rw - bind /dev/null rw",
        )
        self.assertTrue(env.is_android)
        self.assertFalse(env.is_proot)
        self.assertEqual(env.execution_layer, "android_native")


if __name__ == "__main__":
    unittest.main()
