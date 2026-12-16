from dataclasses import dataclass

from vidur.config.base_fixed_config import BaseFixedConfig
from vidur.logger import init_logger
from vidur.types import DeviceSKUType

logger = init_logger(__name__)


@dataclass
class BaseDeviceSKUConfig(BaseFixedConfig):
    fp16_tflops: int
    total_memory_gb: int

    # HBM stack geometry. Capacities and bandwidths use decimal GB / GBps,
    # matching vendor datasheets. stacks_per_gpu == 0 means the device has no
    # HBM stacks (for example GDDR6 boards) and stack-level HBM/HBF split is
    # not applicable.
    memory_type: str = "HBM"
    stacks_per_gpu: int = 0
    stack_capacity_gb: float = 0.0
    stack_bandwidth_gbps: float = 0.0
    gpu_bandwidth_gbps: float = 0.0
    physical_memory_gb: float = 0.0
    usable_memory_gb: float = 0.0
    stack_provenance: str = "NOT_APPLICABLE"

    def stack_geometry(self) -> dict:
        """Return the stack split basis or raise for non-stackable devices."""
        sku = str(self.get_type())
        if self.stacks_per_gpu <= 0:
            raise ValueError(
                "stack geometry unavailable for %s: %s with 0 HBM stacks; "
                "stack-level HBM/HBF split is not applicable"
                % (sku, self.memory_type)
            )
        if self.stack_provenance == "UNVERIFIED":
            raise ValueError(
                "stack geometry unavailable for %s: stack layout is UNVERIFIED"
                % sku
            )
        return {
            "device_sku": sku,
            "memory_type": self.memory_type,
            "stacks_per_gpu": self.stacks_per_gpu,
            "stack_capacity_gb": self.stack_capacity_gb,
            "stack_bandwidth_gbps": self.stack_bandwidth_gbps,
            "gpu_bandwidth_gbps": self.gpu_bandwidth_gbps,
            "physical_memory_gb": self.physical_memory_gb,
            "usable_memory_gb": self.usable_memory_gb,
            "provenance": self.stack_provenance,
        }


@dataclass
class A40DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 150
    total_memory_gb: int = 45
    memory_type: str = "GDDR6"
    stacks_per_gpu: int = 0
    physical_memory_gb: float = 48.0
    usable_memory_gb: float = 45.0
    gpu_bandwidth_gbps: float = 696.0
    stack_provenance: str = "NOT_APPLICABLE"

    @staticmethod
    def get_type():
        return DeviceSKUType.A40


@dataclass
class A100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 312
    total_memory_gb: int = 80
    memory_type: str = "HBM2e"
    stacks_per_gpu: int = 5
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 407.8
    gpu_bandwidth_gbps: float = 2039.0
    physical_memory_gb: float = 80.0
    usable_memory_gb: float = 80.0
    stack_provenance: str = "DERIVED"

    @staticmethod
    def get_type():
        return DeviceSKUType.A100


@dataclass
class A100PCIeDeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 312
    total_memory_gb: int = 80
    memory_type: str = "HBM2e"
    stacks_per_gpu: int = 5
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 387.0
    gpu_bandwidth_gbps: float = 1935.0
    physical_memory_gb: float = 80.0
    usable_memory_gb: float = 80.0
    stack_provenance: str = "DERIVED"

    @staticmethod
    def get_type():
        return DeviceSKUType.A100_PCIE


@dataclass
class H20DeviceSKUConfig(BaseDeviceSKUConfig):
    """H20 SXM5 141GB.

    Stack layout is an estimate: 6 x 24 GB HBM3e (144 GB physical, 141 GB
    platform usable) at the H20-family 4.0 TB/s. Replace with a real SKU
    datasheet when available.
    """

    fp16_tflops: int = 148
    fp8_tflops: int = 296
    total_memory_gb: int = 141
    memory_type: str = "HBM3e"
    stacks_per_gpu: int = 6
    stack_capacity_gb: float = 24.0
    stack_bandwidth_gbps: float = 4000.0 / 6.0
    gpu_bandwidth_gbps: float = 4000.0
    physical_memory_gb: float = 144.0
    usable_memory_gb: float = 141.0
    stack_provenance: str = "ESTIMATED"

    @staticmethod
    def get_type():
        return DeviceSKUType.H20


@dataclass
class H20_96GBDeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 148
    fp8_tflops: int = 296
    total_memory_gb: int = 96
    memory_type: str = "HBM3"
    stacks_per_gpu: int = 6
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 4000.0 / 6.0
    gpu_bandwidth_gbps: float = 4000.0
    physical_memory_gb: float = 96.0
    usable_memory_gb: float = 96.0
    stack_provenance: str = "SECONDARY_SOURCE"

    @staticmethod
    def get_type():
        return DeviceSKUType.H20_96G


@dataclass
class H100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 1000
    total_memory_gb: int = 80
    memory_type: str = "HBM3"
    stacks_per_gpu: int = 5
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 670.0
    gpu_bandwidth_gbps: float = 3350.0
    physical_memory_gb: float = 80.0
    usable_memory_gb: float = 80.0
    stack_provenance: str = "DERIVED"

    @staticmethod
    def get_type():
        return DeviceSKUType.H100


@dataclass
class H100PCIeDeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 1000
    total_memory_gb: int = 80
    memory_type: str = "HBM2e"
    stacks_per_gpu: int = 5
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 400.0
    gpu_bandwidth_gbps: float = 2000.0
    physical_memory_gb: float = 80.0
    usable_memory_gb: float = 80.0
    stack_provenance: str = "ESTIMATED"

    @staticmethod
    def get_type():
        return DeviceSKUType.H100_PCIE


@dataclass
class H800DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 989
    fp8_tflops: int = 1979
    total_memory_gb: int = 80
    memory_type: str = "HBM3"
    stacks_per_gpu: int = 5
    stack_capacity_gb: float = 16.0
    stack_bandwidth_gbps: float = 670.0
    gpu_bandwidth_gbps: float = 3350.0
    physical_memory_gb: float = 80.0
    usable_memory_gb: float = 80.0
    stack_provenance: str = "ESTIMATED"

    @staticmethod
    def get_type():
        return DeviceSKUType.H800


@dataclass
class B200DeviceSKUConfig(BaseDeviceSKUConfig):
    # B200 packages two dies; 2250 TFLOPS BF16 dense is the package total
    # (1125 TFLOPS per die). Compute is modelled per die in this repo.
    # total_memory_gb is the platform-usable capacity (180 GB); the physical
    # stack total is 8 x 24 GB = 192 GB.
    fp16_tflops: int = 2250
    fp8_tflops: int = 4500
    total_memory_gb: int = 180
    memory_type: str = "HBM3e"
    stacks_per_gpu: int = 8
    stack_capacity_gb: float = 24.0
    stack_bandwidth_gbps: float = 1000.0
    gpu_bandwidth_gbps: float = 8000.0
    physical_memory_gb: float = 192.0
    usable_memory_gb: float = 180.0
    stack_provenance: str = "DERIVED"

    @staticmethod
    def get_type():
        return DeviceSKUType.B200