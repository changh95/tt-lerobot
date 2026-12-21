"""Native Tenstorrent Blackhole ``ttnn`` reward models for LeRobot (Priority 4).

Supports:
  - ``Robometer-4B`` (``lerobot/Robometer-4B``) via ``attach_tt_robometer``
  - Zero-shot ``TOPReward`` (``Qwen/Qwen3-VL-4B-Instruct``) via ``attach_tt_topreward``
  - 1-chip and 4-chip episode-parallel dataset scoring via ``tt-lerobot-score``
"""

from .qwen3_vl_prefill import Qwen3VLPrefillConfig, Qwen3VLPrefillEngine
from .robometer_ttnn import TTRobometerEngine, attach_tt_robometer
from .topreward_ttnn import TTTOPRewardEngine, attach_tt_topreward

__all__ = [
    "Qwen3VLPrefillConfig",
    "Qwen3VLPrefillEngine",
    "TTRobometerEngine",
    "TTTOPRewardEngine",
    "attach_tt_robometer",
    "attach_tt_topreward",
]
