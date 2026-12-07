#!/usr/bin/env python3
"""Runner untuk baseline models tanpa module path issue."""

import sys
sys.path.insert(0, '.')

from experiments.baselines import main

if __name__ == "__main__":
    main()
