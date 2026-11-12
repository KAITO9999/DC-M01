# Educational Virtual Linux workspace placeholder

This directory is a logical workspace root for a future isolated execution backend.
It is not a VM, container, mount namespace, or OS security boundary.

Current runtime status:
- Policy broker: configs/virtual_linux_policy.json
- Default policy: allowlist
- Process execution: disabled
- OS isolation: unverified
- Initial network capability: read-only search through the host provider only

Do not launch user/model-supplied code from this directory. Enable a runner only after
the P6 OS-enforced isolation and resource quota tests pass and the required code
benchmark gates are met.
