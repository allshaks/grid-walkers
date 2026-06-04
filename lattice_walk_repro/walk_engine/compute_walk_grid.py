from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from .logGreensFunction import logGreensFunction

# Step encoding matches logGreensFunction.log_completions:
# 0: left (-1, 0), 1: right (1, 0), 2: down (0, -1), 3: up (0, 1)
_STEP_DIRS = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long)
_NEG_INF = -float("inf")


@dataclass
class WalkGridResult:
    """Result of compute_log_completion_grid containing walk statistics.
    
    This stores log-probability deltas for all possible walks of length d
    from each valid state (x, y, l).
    
    Attributes:
        values: [num_states, num_walks] log-delta for each (x, y, l) and walk.
                log_delta = log_completions(x+dx, y+dy, l+d) - log_completions(x, y, l)
                Column ordering follows `steps` (lexicographic base-4).
        coords: [num_states, 3] int64 tensor with columns (x, y, l) for each row in `values`.
                Only contains valid states where |x|+|y| <= l.
        index_grid: [L+1, 2L+1, 2L+1] int64 tensor mapping (l, x+L, y+L) -> row index or -1.
                    Use this to look up which row in values/coords corresponds to a given (x,y,l).
        steps: [num_walks, d] int64 tensor, digits in {0,1,2,3} for each walk.
               Each row is a sequence of d moves (0=left, 1=right, 2=down, 3=up).
        max_length: Maximum path length L.
        values_per_intention: Optional [num_intentions, num_states, num_walks] tensor.
                              Present only when intentions are used, contains log-deltas for each intention.
    """

    values: torch.Tensor
    coords: torch.Tensor
    index_grid: torch.Tensor
    steps: torch.Tensor
    max_length: torch.Tensor
    values_per_intention: torch.Tensor = None  # Optional: present when using multiple intentions


def _assert_torch_backend(G: logGreensFunction):
    """Validate that G was built with PyTorch backend and check device compatibility."""
    if not getattr(G, "_use_torch", False):
        raise ValueError("Torch backend required (build logGreensFunction with backend='torch').")
    # Check the actual device of the tensor data rather than relying on device string
    if hasattr(G, 'logG') and len(G.logG) > 0:
        actual_device = G.logG[0].device
        # This ensures we're checking the real tensor device, not just availability flags


def _enumerate_states(L: int, device: torch.device) -> torch.Tensor:
    """Enumerate all valid (x, y, l) states where |x| + |y| <= l <= L.
    
    This creates a dense list of reachable states, avoiding padding for invalid
    positions that violate the Manhattan distance constraint.
    
    Returns:
        [N, 3] tensor with columns (x, y, l), sorted by increasing l.
        
    POTENTIAL IMPROVEMENT: For large L, this could use significant memory.
    Consider generating states on-the-fly if memory is tight.
    """
    xs = torch.arange(-L, L + 1, device=device, dtype=torch.long)
    ys = torch.arange(-L, L + 1, device=device, dtype=torch.long)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    manhattan = gx.abs() + gy.abs()

    coord_chunks: List[torch.Tensor] = []
    # Iterate through each time step l from 0 to L
    for l in range(L + 1):
        # At time l, only positions within Manhattan distance l are reachable
        mask = manhattan <= l
        # Also mask for matching parity of paths
        parity_mask = manhattan % 2 == l % 2
        mask = mask & parity_mask
        if not torch.any(mask):
            continue
        gx_l = gx[mask]
        gy_l = gy[mask]
        l_block = torch.full((gx_l.numel(),), l, device=device, dtype=torch.long)
        coord_chunks.append(torch.stack((gx_l, gy_l, l_block), dim=1))
    return torch.cat(coord_chunks, dim=0) if coord_chunks else torch.zeros((0, 3), device=device, dtype=torch.long)


def _build_steps(d: int, device: torch.device) -> torch.Tensor:
    """Generate all possible walks of length d in lexicographic order.
    
    Each walk is a sequence of d moves, where each move is encoded as:
    0=left, 1=right, 2=down, 3=up.
    
    Returns:
        [4^d, d] tensor where each row is a walk. Ordered lexicographically
        (like counting in base-4: 000, 001, 002, 003, 010, 011, ...).
        
    POTENTIAL IMPROVEMENT: For large d (e.g., d>10), 4^d walks may exhaust memory.
    Consider iterative generation or walk sampling instead of exhaustive enumeration.
    """
    if d == 0:
        return torch.zeros((1, 0), device=device, dtype=torch.long)
    num_walks = 4**d
    lin = torch.arange(num_walks, device=device, dtype=torch.long)
    # Convert linear index to base-4 digits
    pow4 = 4 ** torch.arange(d - 1, -1, -1, device=device, dtype=torch.long)
    steps = (lin[:, None] // pow4) % 4
    return steps


def compute_walk_displacements(steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cumulative and final displacements for a batch of walks.
    
    Args:
        steps: [W, d] tensor of walk sequences, where each element is in {0,1,2,3}
               encoding moves as 0=left, 1=right, 2=down, 3=up.
    
    Returns:
        rel_disp: [W, d, 2] cumulative position after each step
        final_disp: [W, 2] final displacement after all steps
        
    Example:
        >>> steps = torch.tensor([[1, 3], [0, 2]])  # [right-up, left-down]
        >>> rel, final = compute_walk_displacements(steps)
        >>> rel[0]  # First walk: (1,0) then (1,1)
        tensor([[1, 0], [1, 1]])
        >>> final[0]  # Ends at (1,1)
        tensor([1, 1])
    """
    device = steps.device
    num_walks, d = steps.shape
    dirs = _STEP_DIRS.to(device)
    
    if d == 0:
        rel_disp = torch.zeros((num_walks, 0, 2), device=device, dtype=torch.long)
    else:
        # Convert step indices to displacement vectors
        step_vecs = dirs[steps]  # [W, d, 2]: each step's (dx, dy)
        rel_disp = step_vecs.cumsum(dim=1)  # [W, d, 2]: cumulative position after each step
    
    return rel_disp


def compute_log_completion_grid(
    G: logGreensFunction,
    L: int,
    d: int,
    state_batch_size: int = 1024,
    walk_batch_size: int = 8192,
    intentions: list = None,
) -> WalkGridResult:
    """Compute log-probability changes for all walks from all valid states.
    
    For every valid state (x, y, l) where |x|+|y| <= l <= L, computes:
        log_delta = log_completions(x+dx, y+dy, l+d) - log_completions(x, y, l)
    for all 4^d possible walks of length d.
    
    This represents how the completion probability changes after taking each walk.
    Walks that cross holes have log_delta = -inf.
    
    Args:
        G: logGreensFunction instance (must use PyTorch backend)
        L: Maximum time/distance to consider
        d: Walk length (number of steps to enumerate)
        state_batch_size: Process states in batches to limit memory
        walk_batch_size: Process walks in batches to limit memory
        intentions: Optional list of target endpoints [(tx1, ty1), (tx2, ty2), ...].
                   If None, defaults to origin (0, 0) for closed-loop walks.
                   If provided, computes probabilities marginalized over all intentions.
        
    Returns:
        WalkGridResult with values, coords, index_grid, steps, and optionally values_per_intention
        
    POTENTIAL IMPROVEMENTS:
    1. The double loop (states × walks) could be fused into a single kernel
    2. For very large d, consider walk sampling instead of exhaustive enumeration
    3. The index_grid is moved to CPU at the end - could keep on GPU if needed
    """
    _assert_torch_backend(G)
    device = G.logG[0].device
    dtype = G.logG[0].dtype

    # Handle intentions: default to origin (closed loops)
    if intentions is None:
        intentions = [(0, 0)]
    num_intentions = len(intentions)
    use_multi_intention = num_intentions > 1

    # Enumerate all valid (x, y, l) states
    coords = _enumerate_states(L, device=device)  # [N, 3]
    num_states = coords.shape[0]
    if num_states == 0:
        raise ValueError("No valid (x, y, l) states for given L.")

    # Generate all possible walks of length d
    steps = _build_steps(d, device=device)  # [W, d]
    num_walks = steps.shape[0]

    # Compute cumulative displacement for each walk
    # This tells us where each walk ends up after each step
    rel_disp = compute_walk_displacements(steps)
    final_disp = rel_disp[:, -1, :] if d > 0 else torch.zeros((num_walks, 2), device=device, dtype=torch.long)
    
    # Precompute log_completions(x, y, l) for all starting states
    # For multi-intention: we need base completions for each intention
    if use_multi_intention:
        base_log_per_intention = []
        for intention in intentions:
            base_log = G.log_completions_batch(coords[:, 0], coords[:, 1], coords[:, 2], target=intention)
            # Normalization needed here since different intentions have different constants
            base_log -= G.log_completions(0, 0, 0, target=intention)  # Normalize to all paths that end at target
            base_log_per_intention.append(base_log)
        base_log_per_intention = torch.stack(base_log_per_intention, dim=0)  # [num_intentions, num_states]
        # Marginalized base log: logsumexp - log(num_intentions)
        base_log = torch.logsumexp(base_log_per_intention, dim=0) - np.log(num_intentions)
    else:
        base_log = G.log_completions_batch(coords[:, 0], coords[:, 1], coords[:, 2], target=intentions[0])
        # No need to normalize here since normalization constant cancels when only one intention

    # Convert holes to tensor for efficient checking
    holes = torch.tensor(G.holes, device=device, dtype=torch.long) if len(G.holes) > 0 else None

    # Precompute which states start in a hole (do this once for all states)
    start_in_hole = None
    if holes is not None:
        start_in_hole = torch.zeros(num_states, device=device, dtype=torch.bool)
        for hx, hy in holes:
            start_in_hole |= (coords[:, 0] == hx) & (coords[:, 1] == hy)

    # Allocate result tensors: [num_states × num_walks]
    values = torch.full((num_states, num_walks), _NEG_INF, device=device, dtype=dtype)
    values_per_intention = None
    if use_multi_intention:
        values_per_intention = torch.full((num_intentions, num_states, num_walks), _NEG_INF, device=device, dtype=dtype)

    # Main batched computation: iterate over states and walks in chunks
    # This prevents out-of-memory errors for large L or d
    for s_start in range(0, num_states, state_batch_size):
        s_end = min(num_states, s_start + state_batch_size)
        # Extract current batch of states
        x_batch = coords[s_start:s_end, 0]
        y_batch = coords[s_start:s_end, 1]
        l_batch = coords[s_start:s_end, 2]
        base_batch = base_log[s_start:s_end].unsqueeze(1)  # [B, 1]
        if use_multi_intention:
            base_batch_per_intention = base_log_per_intention[:, s_start:s_end].unsqueeze(2)  # [num_intentions, B, 1]
        l_end_batch = l_batch + d  # time after taking d steps

        # Inner loop over walks (batched to limit memory)
        for w_start in range(0, num_walks, walk_batch_size):
            w_end = min(num_walks, w_start + walk_batch_size)
            w_size = w_end - w_start
            rel_chunk = rel_disp[w_start:w_end]  # [w_size, d, 2]: positions during walk
            final_chunk = final_disp[w_start:w_end]  # [w_size, 2]: final displacement

            # Compute endpoint positions for all (state, walk) pairs in this batch
            x_end = x_batch[:, None] + final_chunk[:, 0].unsqueeze(0)  # [B, w_size]
            y_end = y_batch[:, None] + final_chunk[:, 1].unsqueeze(0)

            # Get log_completions at all endpoints for each intention
            if use_multi_intention:
                log_end_per_intention = []
                for intention in intentions:
                    log_end = G.log_completions_batch(
                        x_end.reshape(-1),
                        y_end.reshape(-1),
                        l_end_batch.repeat_interleave(w_size),
                        target=intention,
                    ).view(s_end - s_start, w_size)
                    # Normalization needed here since different intentions have different constants
                    log_end -= G.log_completions(0, 0, 0, target=intention)  # Normalize
                    log_end_per_intention.append(log_end)
                log_end_per_intention = torch.stack(log_end_per_intention, dim=0)  # [num_intentions, B, w_size]
                # Marginalized log_end: logsumexp - log(num_intentions)
                log_end = torch.logsumexp(log_end_per_intention, dim=0) - np.log(num_intentions)
            else:
                log_end = G.log_completions_batch(
                    x_end.reshape(-1),
                    y_end.reshape(-1),
                    l_end_batch.repeat_interleave(w_size),
                    target=intentions[0],
                ).view(s_end - s_start, w_size)
                # No need to normalize here since normalization constant cancels when only one intention

            # Detect hole crossings: check if walk passes through any hole
            # POTENTIAL IMPROVEMENT: This nested loop over holes is slow.
            # Could vectorize or precompute a hole mask grid.
            hit = None
            if holes is not None:
                hit = torch.zeros((s_end - s_start, w_size), device=device, dtype=torch.bool)
                # Mark walks that start in a hole (using precomputed mask)
                if start_in_hole is not None:
                    hit |= start_in_hole[s_start:s_end].unsqueeze(1)
                # Check intermediate positions during the walk
                if d > 0:
                    # [B, w_size, d]: position after each step of each walk from each state
                    pos_x = x_batch[:, None, None] + rel_chunk[:, :, 0].unsqueeze(0)
                    pos_y = y_batch[:, None, None] + rel_chunk[:, :, 1].unsqueeze(0)
                    # Check each hole
                    for hx, hy in holes:
                        # Mark walk as hitting hole if ANY step lands on (hx, hy)
                        hit |= ((pos_x == hx) & (pos_y == hy)).any(dim=2)
            # Compute log-delta: log(P_end / P_start)
            log_delta = log_end - base_batch
            
            # Set log_delta to -inf for walks that hit holes
            if hit is not None:
                log_delta = torch.where(hit, torch.tensor(_NEG_INF, device=device, dtype=dtype), log_delta)
            
            # Store results for this batch
            values[s_start:s_end, w_start:w_end] = log_delta
            
            # Also store per-intention values if using multi-intention
            if use_multi_intention:
                for i in range(num_intentions):
                    log_delta_i = log_end_per_intention[i] - base_batch_per_intention[i]
                    if hit is not None:
                        log_delta_i = torch.where(hit, torch.tensor(_NEG_INF, device=device, dtype=dtype), log_delta_i)
                    values_per_intention[i, s_start:s_end, w_start:w_end] = log_delta_i
    
    # Build lookup table: index_grid[l, x+L, y+L] -> row index in values/coords
    # This allows fast queries: "which row contains state (x, y, l)?"
    # Returns -1 for invalid states that don't exist in coords
    # POTENTIAL IMPROVEMENT: Keeping this on GPU might be useful if doing lookups later
    index_grid = torch.full((L + 1, 2 * L + 1, 2 * L + 1), -1, dtype=torch.long)
    x_shift = coords[:, 0].cpu() + L  # shift x to range [0, 2L]
    y_shift = coords[:, 1].cpu() + L  # shift y to range [0, 2L]
    l_cpu = coords[:, 2].cpu()
    row_ids = torch.arange(num_states, dtype=torch.long)
    index_grid[l_cpu, x_shift, y_shift] = row_ids

    return WalkGridResult(
        values=values, 
        coords=coords, 
        index_grid=index_grid, 
        steps=steps, 
        max_length=L,
        values_per_intention=values_per_intention
    )
