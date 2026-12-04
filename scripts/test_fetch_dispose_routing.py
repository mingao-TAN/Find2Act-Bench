"""Check that bounding preserves admissible paths from actual upstream A*."""
import cv2
import numpy as np
from omnigibson.utils.motion_planning_utils import astar
from fetch_dispose_routing import bounded_upstream_path

count=0
for seed in range(12):
    rng=np.random.default_rng(seed)
    grid=((rng.random((32,32))>.18)*255).astype(np.uint8)
    a,b=(10,10),(18,18);grid[a]=grid[b]=255
    _,labels=cv2.connectedComponents(grid,connectivity=8)
    reference=astar(grid,a,b)
    for max_length in [8.,14.,25.]:
        bounded=bounded_upstream_path(grid,labels,a,b,1.,max_length,astar)
        distance=lambda path:float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())
        if reference is not None and distance(reference)<=max_length:
            assert bounded is not None
            assert abs(distance(reference)-distance(bounded))<1e-5
        if bounded is not None and distance(bounded)<=max_length:
            assert reference is not None
            assert abs(distance(reference)-distance(bounded))<1e-5
        count+=1
print(f"{count} bounded/full upstream A* comparisons passed (CPU only)")
