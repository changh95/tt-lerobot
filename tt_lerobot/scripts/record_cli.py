"""Upstream-identical ``tt-lerobot-record`` wrapper over ``lerobot.scripts.lerobot_record``.

Accepts the **exact same ``RecordConfig`` CLI flags and YAML configs** as ``lerobot-record``
for robot teleoperation and LeRobotDataset v3 data collection (including streaming video
encoding, resume, Rerun display, and Hugging Face Hub push).
For policy deployment & rollout recording on Blackhole, use ``tt-lerobot-rollout``.
"""

from lerobot.scripts.lerobot_record import main as _upstream_record_main
from lerobot.utils.import_utils import register_third_party_plugins


def main() -> None:
    register_third_party_plugins()
    _upstream_record_main()


if __name__ == "__main__":
    main()
