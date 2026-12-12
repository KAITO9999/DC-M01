"""DC-M01 compute foundation APIs."""

from src.foundations.compute.adaptive_scheduler import (
    WorkloadAwareScheduler,
    WorkloadPerformanceLedger,
)
from src.foundations.compute.adaptive_width import (
    benchmark_gru_width_candidates,
    estimate_gru_training_memory_bytes,
    select_width_candidate,
)
from src.foundations.compute.burn_executor import (
    BurnDartsExecutor,
    BurnFlexExecutor,
    BurnMatmulTask,
    BurnUnavailable,
)
from src.foundations.compute.effective_neuron_benchmark import (
    benchmark_effective_neurons,
)
from src.foundations.compute.effective_neuron_runtime import (
    EffectiveNeuronRuntime,
    NeuronState,
)
from src.foundations.compute.nnapi_executor import (
    NNAPIExecutionError,
    NNAPIExecutor,
    NNAPIUnavailable,
)
from src.foundations.compute.placement_ledger import PlacementLedger
from src.foundations.compute.resident_memory import ResidentMemoryStore
from src.foundations.compute.starpu_darts import (
    AccessMode,
    DartsTaskScheduler,
    DataAccess,
    DataHandleState,
    TaskGraphError,
    TaskSpec,
    TransferProfile,
)
from src.foundations.compute.workload import (
    ExecutionMeasurement,
    WorkloadDescriptor,
    measure_execution,
)

__all__ = [
    "AccessMode",
    "BurnDartsExecutor",
    "BurnFlexExecutor",
    "BurnMatmulTask",
    "BurnUnavailable",
    "DartsTaskScheduler",
    "DataAccess",
    "DataHandleState",
    "EffectiveNeuronRuntime",
    "ExecutionMeasurement",
    "NNAPIExecutionError",
    "NNAPIExecutor",
    "NNAPIUnavailable",
    "NeuronState",
    "PlacementLedger",
    "ResidentMemoryStore",
    "TaskGraphError",
    "TaskSpec",
    "TransferProfile",
    "WorkloadAwareScheduler",
    "WorkloadDescriptor",
    "WorkloadPerformanceLedger",
    "benchmark_effective_neurons",
    "benchmark_gru_width_candidates",
    "estimate_gru_training_memory_bytes",
    "measure_execution",
    "select_width_candidate",
]
