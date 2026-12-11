"""Default Week 8 Physical HOI Pick-Carry-Place Entrypoint (Week 8 v4: SIGGRAPH Asia 2019 NSM-HOI).

Preserved historical Week 8 versions (all kept intact in sim/):
  - Week 8 v1 (2-Expert Baseline):          sim/hoi_v1_baseline.py
  - Week 8 v2 (3-Expert FSM, 5/10 strict):  sim/g1_23dof_hoi_pcp_v2.py
  - Week 8 v4 (Unified NSM-HOI, 8/10):      sim/g1_23dof_hoi_nsm_v4_sim.py (default below!)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g1_23dof_hoi_nsm_v4_sim import NSMHOIController, main, run_benchmark_and_showcase, run_interactive_viewer  # noqa: F401

if __name__ == "__main__":
    main()
