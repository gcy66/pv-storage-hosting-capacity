"""按阶段顺序复现全部实验和图表。"""

from __future__ import annotations

import subprocess
import sys


COMMANDS = [
    ["-m", "scripts.run_baseline"],
    ["-m", "scripts.run_timeseries", "--output-dir", "outputs/stage3"],
    ["-m", "scripts.run_hosting_capacity"],
    ["-m", "scripts.run_storage_rule"],
    ["-m", "scripts.run_storage_optimization"],
    ["-m", "scripts.run_stage7_analysis"],
    ["-m", "scripts.generate_figures"],
]


def main() -> None:
    for command in COMMANDS:
        print(f"\n=== {' '.join(command)} ===", flush=True)
        subprocess.run([sys.executable, *command], check=True)


if __name__ == "__main__":
    main()
