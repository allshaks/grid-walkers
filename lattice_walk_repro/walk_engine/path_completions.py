"""Utilities for computing walk completions from arbitrary paths."""

import torch
from typing import List, Tuple, Union

from .logGreensFunction import logGreensFunction
from .compute_walk_grid import WalkGridResult


def get_path_endpoint(path: Union[List[int], torch.Tensor]) -> Tuple[int, int]:
    """Compute the endpoint (x, y) after following a path from origin.
    
    Args:
        path: Sequence of moves in {0, 1, 2, 3} where:
              0=left (-1,0), 1=right (1,0), 2=down (0,-1), 3=up (0,1)
    
    Returns:
        (x, y): Final position after taking all steps in the path
    """
    # Step directions: 0=left, 1=right, 2=down, 3=up
    step_dirs = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long)
    
    if len(path) == 0:
        return 0, 0
    
    # Get displacement vectors for each step and sum them
    displacements = step_dirs[(path + 1).cpu()]  # [len(path), 2]
    final_pos = displacements.sum(dim=0)  # [2]
    
    return int(final_pos[0].item()), int(final_pos[1].item())

def path_crosses_hole(
    path: Union[List[int], torch.Tensor],
    holes: List[Tuple[int, int]]
) -> bool:
    """Check if a path crosses any hole.
    
    Args:
        path: Sequence of moves in {0, 1, 2, 3}
        holes: List of (x, y) coordinates that are blocked
    
    Returns:
        True if the path passes through any hole (including starting at a hole)
    """
    if len(holes) == 0:
        return False
    
    if isinstance(path, list):
        path = torch.tensor(path, dtype=torch.long)
    
    # Step directions: 0=left, 1=right, 2=down, 3=up
    # Create on same device as path
    step_dirs = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], 
                             dtype=torch.long, device=path.device)
    
    # Check if starting position (0, 0) is a hole
    for hx, hy in holes:
        if hx == 0 and hy == 0:
            return True
    
    if len(path) == 0:
        return False
    
    # Compute cumulative positions along the path
    displacements = step_dirs[path]  # [len(path), 2]
    positions = displacements.cumsum(dim=0)  # [len(path), 2]
    
    # Check each hole against all positions in the path
    for hx, hy in holes:
        # Check if any position matches this hole
        matches = (positions[:, 0] == hx) & (positions[:, 1] == hy)
        if matches.any():
            return True
    
    return False


def get_completions_for_path(
    path: Union[List[int], torch.Tensor],
    grid_result: WalkGridResult,
    G: logGreensFunction
) -> torch.Tensor:
    """Get log-completion deltas for all possible walks from the endpoint of a path.
    
    Given a path of length l ending at (x, y), returns the log-delta values for
    all possible d-step walks from that position. If the path crosses a hole,
    returns an array of -inf values.
    
    Args:
        path: Sequence of moves in {0, 1, 2, 3} from origin
        grid_result: Precomputed WalkGridResult from compute_log_completion_grid
        G: The logGreensFunction instance used to build grid_result
    
    Returns:
        Tensor of shape [num_walks] containing log-delta for each possible walk.
        Returns all -inf if the path crosses a hole.
    
    Example:
        >>> # Build grid for walks of length d=2 up to time L=10
        >>> grid = compute_log_completion_grid(G, L=10, d=2)
        >>> # Get completions from endpoint of path [0, 1, 3] (left, right, up)
        >>> completions = get_completions_for_path([0, 1, 3], grid, G, L=10)
        >>> # completions[i] is log_delta for the i-th walk from (0, 1, 3)
    """
    num_walks = grid_result.steps.shape[0]
    device = grid_result.values.device
    dtype = grid_result.values.dtype
    
    L = grid_result.max_length
    
    if isinstance(path, list):
        path = torch.tensor(path, dtype=torch.long, device=device)
    elif path.device != device:
        path = path.to(device)
    
    # Check if path crosses any hole
    if path_crosses_hole(path, G.holes):
        return torch.full((num_walks,), -float("inf"), device=device, dtype=dtype)
    
    # Step directions: 0=left, 1=right, 2=down, 3=up
    step_dirs = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], 
                             dtype=torch.long, device=device)
    
    # Get endpoint and path length
    if len(path) == 0:
        x0, y0, l = 0, 0, 0
    else:
        displacements = step_dirs[path]
        final_pos = displacements.sum(dim=0)
        x0, y0 = int(final_pos[0].item()), int(final_pos[1].item())
        l = len(path)
    
    # Look up the state index in the grid
    if l > L or abs(x0) > L or abs(y0) > L:
        # Path goes beyond the precomputed grid
        return torch.full((num_walks,), -float("inf"), device=device, dtype=dtype)
    
    # Use index_grid to find the row corresponding to (x0, y0, l)
    row_idx = grid_result.index_grid[l, x0 + L, y0 + L]
    
    if row_idx == -1:
        # State doesn't exist in grid (shouldn't happen if |x0|+|y0| <= l)
        print("State doesn't exist in grid")
        print(f"l = {l}, x0 = {x0}, y0 = {y0}")
        return torch.full((num_walks,), -float("inf"), device=device, dtype=dtype)
    
    # Return the row of log-deltas for this state
    return grid_result.values[row_idx, :]


def get_completions_for_paths_batch(
    paths: torch.Tensor,
    grid_result: WalkGridResult,
    G: logGreensFunction
) -> torch.Tensor:
    """Get log-completion deltas for multiple paths in parallel.
    
    Given a batch of paths, returns log-delta values for all possible walks
    from each path's endpoint. Paths that cross holes get -inf values.
    
    Args:
        paths: Tensor of shape [N, path_length] containing N paths,
               each a sequence of moves in {0, 1, 2, 3}
        grid_result: Precomputed WalkGridResult from compute_log_completion_grid
        G: The logGreensFunction instance used to build grid_result
    
    Returns:
        Tensor of shape [N, num_walks] where result[i, j] is the log-delta
        for walk j starting from the endpoint of path i.
    
    Example:
        >>> paths = torch.tensor([[0, 1, 3], [1, 3, 0], [2, 2, 1]])
        >>> completions = get_completions_for_paths_batch(paths, grid, G, L=10)
        >>> # completions[0] are the walk values from endpoint of path [0, 1, 3]
    """
    num_paths = paths.shape[0]
    path_length = paths.shape[1]
    num_walks = grid_result.steps.shape[0]
    device = grid_result.values.device
    dtype = grid_result.values.dtype
    L = grid_result.max_length
    
    # Move paths to device if needed
    if paths.device != device:
        paths = paths.to(device)
    
    # Initialize result tensor with -inf
    result = torch.full((num_paths, num_walks), -float("inf"), device=device, dtype=dtype)
    
    # Step directions for vectorized computation
    step_dirs = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], 
                             dtype=torch.long, device=device)
    
    # Process each path
    for i in range(num_paths):
        path = paths[i]
        
        # Check if path crosses hole
        if path_crosses_hole(path, G.holes):
            continue  # Already -inf
        
        # Get endpoint and length
        displacements = step_dirs[path]
        final_pos = displacements.sum(dim=0)
        x0, y0 = int(final_pos[0].item()), int(final_pos[1].item())
        l = path_length
        
        # Check bounds
        if l > L or abs(x0) > L or abs(y0) > L:
            continue  # Already -inf
        
        # Look up state
        row_idx = grid_result.index_grid[l, x0 + L, y0 + L]
        
        if row_idx == -1:
            continue  # Already -inf
        
        # Copy the completions for this path
        result[i, :] = grid_result.values[row_idx, :]
    
    return result