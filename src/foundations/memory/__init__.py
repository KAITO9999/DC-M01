"""DC-M01 architecture package."""

from src.foundations.memory.disk_backed_tiered_store import (
    DiskBackedTieredCognitiveMemory,
)
from src.foundations.memory.preallocation import (
    MemoryObservation,
    PreallocationArena,
    StartupPreallocation,
    observe_linux_memory,
    preallocation_candidate,
    storage_preallocation_default,
)
from src.foundations.memory.tiered_store import (
    MemoryEntry,
    MemoryTier,
    TieredCognitiveMemory,
)

__all__ = [
    "DiskBackedTieredCognitiveMemory",
    "MemoryEntry",
    "MemoryObservation",
    "MemoryTier",
    "PreallocationArena",
    "StartupPreallocation",
    "TieredCognitiveMemory",
    "observe_linux_memory",
    "preallocation_candidate",
    "storage_preallocation_default",
]
