"""Launch a Python script with a bounded local Isaac Sim derived-data cache."""
import os
from pathlib import Path
import runpy
import sys


def main():
    from isaacsim import SimulationApp

    budget=int(os.environ.get('B1K_DERIVED_CACHE_MB','1024'))
    if budget<128:raise ValueError('B1K_DERIVED_CACHE_MB must be at least 128')
    extra=list(SimulationApp.DEFAULT_LAUNCHER_CONFIG.get('extra_args',[]))
    extra.extend([
        f'--/UJITSO/datastore/localDataStore/largeChunkDiskBudgetMB={budget}',
        '--/UJITSO/datastore/localDataStore/smallChunkDiskBudgetMB=128',
        '--/UJITSO/datastore/localDataStore/largeChunkBucketSizeMB=128',
    ])
    SimulationApp.DEFAULT_LAUNCHER_CONFIG['extra_args']=extra
    script=Path(sys.argv[1]).resolve()
    sys.argv=sys.argv[1:]
    sys.path[0]=str(script.parent)
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()
