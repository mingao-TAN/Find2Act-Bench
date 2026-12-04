"""Restrict an existing planner's input; does not implement a planner."""
import math
import numpy as np


def bounded_upstream_path(grid, labels, source, target, resolution, max_length, astar):
    source,target=np.asarray(source,dtype=int),np.asarray(target,dtype=int)
    shape=np.asarray(grid.shape)
    if np.any(source<0) or np.any(target<0) or np.any(source>=shape) or np.any(target>=shape):
        return None
    if labels[tuple(source)]==0 or labels[tuple(source)]!=labels[tuple(target)]:
        return None
    radius=math.ceil(max_length/resolution)+2
    low=np.maximum(source-radius,0);high=np.minimum(source+radius+1,shape)
    if np.any(target<low) or np.any(target>=high):return None
    cropped=grid[low[0]:high[0],low[1]:high[1]]
    path=astar(cropped,tuple((source-low).tolist()),tuple((target-low).tolist()))
    if path is None:return None
    return np.asarray(path)+low
