import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# Computes log of the number of lattice walks on a 2D grid with obstacles (holes).
# Uses a rotated coordinate system for efficient computation.
class logGreensFunction:
    def __init__(self, top, holes, backend="numpy", device=None, dtype=None):
        """
        logG — list of length (top+1), where
            logG[k] is a (k+1)x(k+1) int array with
            logG[k][i,j] = log # of length-k walks from (0,0)→(x,y)
                        avoiding `hole`, 
            after the rotation (i,j)<->(x,y) at time k.

        backend: "numpy", "torch", or "auto" (prefers torch when available).
        device: torch device string when backend="torch"; defaults to "cuda" if available else "cpu".
        dtype: np/torch dtype; defaults to float64.

        Example:
            # GPU (PyTorch) build, defaults to float64
            lg = logGreensFunction(top=50, holes=[(2, 0)], backend="torch", device="cuda")
            # CPU build (no torch dependency)
            lg_cpu = logGreensFunction(top=50, holes=[(2, 0)], backend="numpy")
        """
        self.holes = holes
        self.logG = [None] * (top+1)
        self.top = top
        self._use_torch = self._pick_backend(backend)
        self.device = None
        self.dtype = dtype

        # Cache for shifted instances
        self._shifted_cache = {}

        if self._use_torch:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = dtype or torch.float64
            self._build_torch()
        else:
            self.dtype = dtype or np.float64
            self._build_numpy()

    def __getitem__(self, key):
        """Allow direct indexing: lg[k] returns logG[k]."""
        return self.logG[key]

    def _pick_backend(self, backend):
        """Select computation backend based on user preference and availability.
        
        Returns True for PyTorch, False for NumPy.
        """
        if backend not in ("numpy", "torch", "auto"):
            raise ValueError("backend must be 'numpy', 'torch', or 'auto'")
        if backend == "torch":
            if not _TORCH_AVAILABLE:
                raise ImportError("PyTorch is not available; install torch or use backend='numpy'")
            return True
        if backend == "auto":
            return _TORCH_AVAILABLE
        return False

    def _build_numpy(self):
        """Build the Green's function tables using NumPy backend."""
        neg_inf = -np.inf
        top = self.top
        # Allocate work arrays: 'now' holds current time step, 'nxt' holds next time step
        now = np.full((top+1, top+1), neg_inf, dtype=self.dtype)
        nxt = np.full_like(now, neg_inf)

        # Initial condition: log(1 walk of length 0 from origin to origin) = log(1) = 0
        now[0, 0] = 0.0
        self.logG[0] = now[:1, :1].copy()

        # Dynamic programming: build logG[k] from logG[k-1]
        for k in range(top):
            # Reset the next array region
            nxt[:k+2, :k+2] = neg_inf
            a = now[:k+1, :k+1]
            
            # Four transitions: stay, up, right, diagonal (up-right)
            # NOTE: The first line is redundant since logaddexp(-inf, a) = a
            # Could simplify to: nxt[:k+1, :k+1] = a
            nxt[:k+1, :k+1] = a  # stay
            nxt[1:k+2, :k+1] = np.logaddexp(nxt[1:k+2, :k+1], a)  # up
            nxt[:k+1, 1:k+2] = np.logaddexp(nxt[:k+1, 1:k+2], a)  # right
            nxt[1:k+2, 1:k+2] = np.logaddexp(nxt[1:k+2, 1:k+2], a)  # diagonal

            # Block holes: set walk count to zero (log(0) = -inf)
            for xh, yh in self.holes:
                ih, jh = self._grid_to_comp_coords(xh, yh, k + 1)
                if ih.is_integer() and jh.is_integer() and 0 <= ih <= k+1 and 0 <= jh <= k+1:
                    nxt[int(ih), int(jh)] = neg_inf

            # Save this time step and swap buffers
            self.logG[k+1] = nxt[:k+2, :k+2].copy()
            now, nxt = nxt, now

        # logZ = total number of walks of length 'top' ending at origin
        self.logZ = self._lookup_logG(0, 0, top)

    def _build_torch(self):
        """Build the Green's function tables using PyTorch backend."""
        neg_inf = -float("inf")
        top = self.top
        # Allocate work tensors on the specified device
        now = torch.full((top + 1, top + 1), neg_inf, dtype=self.dtype, device=self.device)
        nxt = torch.full_like(now, neg_inf)

        # Initial condition: log(1 walk of length 0 from origin to origin) = log(1) = 0
        now[0, 0] = 0.0
        self.logG[0] = now[:1, :1].clone()

        # Dynamic programming: build logG[k] from logG[k-1]
        for k in range(top):
            # Reset the next tensor region to -inf
            nxt[:k+2, :k+2] = neg_inf
            a = now[:k+1, :k+1]
            
            # Four transitions in rotated coordinate system
            nxt[:k+1, :k+1] = a  # stay in place
            nxt[1:k+2, :k+1] = torch.logaddexp(nxt[1:k+2, :k+1], a)  # move up in i
            nxt[:k+1, 1:k+2] = torch.logaddexp(nxt[:k+1, 1:k+2], a)  # move up in j
            nxt[1:k+2, 1:k+2] = torch.logaddexp(nxt[1:k+2, 1:k+2], a)  # move diagonally

            # Block holes: set log-probability to -inf (impossible to reach)
            # POTENTIAL IMPROVEMENT: This loop could be vectorized for better GPU performance
            for xh, yh in self.holes:
                ih, jh = self._grid_to_comp_coords(xh, yh, k + 1)
                # Check if hole position is valid in computational coordinates
                if ih.is_integer() and jh.is_integer() and 0 <= ih <= k+1 and 0 <= jh <= k+1:
                    nxt[int(ih), int(jh)] = neg_inf

            # Save current time step and swap buffers for next iteration
            self.logG[k+1] = nxt[:k+2, :k+2].clone()
            now, nxt = nxt, now

        # Store total number of closed walks (return to origin after 'top' steps)
        self.logZ = self._lookup_logG(0, 0, top)

    def _grid_to_comp_coords(self, x, y, k):
        """Convert grid coordinates (x, y) to computational coordinates (i, j).
        
        Uses a rotated coordinate system where:
        - i = (x + y + k) / 2
        - j = (x - y + k) / 2
        
        This rotation simplifies the 4-directional lattice walk into array indexing.
        Returns float values that may be non-integer (indicating parity mismatch).
        """
        i = (x + y + k) / 2
        j = (x - y + k) / 2
        return i, j
    
    def _lookup_logG(self, x, y, k):
        """Fixed-length lookup with parity/bounds check.
        
        Returns log(number of k-step walks from origin to (x,y)).
        Returns -inf if:
        - Parity is wrong (can't reach (x,y) in exactly k steps)
        - Out of bounds
        """
        i_num = x + y + k
        j_num = x - y + k
        # Check if coordinates have correct parity (must be even after rotation)
        if (i_num & 1) or (j_num & 1):
            return -np.inf
        i = i_num // 2
        j = j_num // 2
        # Check bounds
        if 0 <= i < self.logG[k].shape[0] and 0 <= j < self.logG[k].shape[1]:
            return self._to_float(self.logG[k][i, j])
        return -np.inf

    def shifted_self(self, shift_x, shift_y):
        """Return a new logGreensFunction shifted by (shift_x, shift_y).
        
        The shifted Green's function counts walks from (shift_x, shift_y) to (x, y).
        This is done by adjusting the holes accordingly.

        Also, caches the shifted instance for efficiency.
        """
        cache_key = (shift_x, shift_y)
        if cache_key in self._shifted_cache:
            return self._shifted_cache[cache_key]
        
        shifted_holes = [[xh - shift_x, yh - shift_y] for (xh, yh) in self.holes]
        shifted_instance = logGreensFunction(
            top=self.top,
            holes=shifted_holes,
            backend="torch" if self._use_torch else "numpy",
            device=self.device,
            dtype=self.dtype
        )
        self._shifted_cache[cache_key] = shifted_instance
        return shifted_instance

    def log_completions(self, x0, y0, l, target=None):
        """Count ways to complete a walk from (x0, y0) to a target position.
        
        Given a partial walk of length l ending at (x0, y0), returns the log of
        the number of ways to reach the target using the remaining (top - l) steps.

        Args:
            x0, y0: Current position after l steps
            l: Number of steps taken so far
            target: Target position (tx, ty) to reach. If None, defaults to origin (0, 0).
        
        Returns:
            log(number of ways to reach target from (x0, y0) in (top - l) steps)
            
        Checks parity to ensure (x0, y0) is reachable in l steps.
        """
        rem = self.top - l  # remaining steps to use
        if rem < 0:
            return -np.inf

        # Check parity of current position and path length
        if l % 2 != (x0 + y0) % 2:
            return -np.inf
        
        # Default target is origin
        if target is None:
            target = (0, 0)
        tx, ty = target
        
        # To go from (x0, y0) to (tx, ty), we need to cover displacement (tx - x0, ty - y0)
        # This is equivalent to counting walks from origin to (tx - x0, ty - y0)
        dx, dy = x0 - tx, y0 - ty
        shifted_G = self.shifted_self(tx, ty)
        return shifted_G._lookup_logG(dx, dy, rem)

    def log_completions_batch(self, x, y, l, target=None):
        """Vectorized version of log_completions for PyTorch tensors.
        
        Computes log_completions for batches of positions simultaneously.
        This is much faster than calling log_completions in a loop when using GPU.
        
        Args:
            x, y, l: Tensors of same shape containing positions and path lengths
            target: Target position (tx, ty) to reach. If None, defaults to origin (0, 0).
            
        Returns:
            Tensor of log(completion counts) with same shape as inputs
        """
        if not self._use_torch:
            raise ValueError("log_completions_batch is only available with backend='torch'.")

        device = self.logG[0].device
        dtype = self.logG[0].dtype
        x = torch.as_tensor(x, device=device, dtype=torch.long)
        y = torch.as_tensor(y, device=device, dtype=torch.long)
        l = torch.as_tensor(l, device=device, dtype=torch.long)

        # Default target is origin
        if target is None:
            target = (0, 0)
        tx, ty = target
        
        # Convert to displacement from current position to target
        dx = x - tx
        dy = y - ty

        rem = self.top - l
        
        # Initialize result tensor
        res = torch.full(rem.shape, -float("inf"), device=device, dtype=dtype)
        valid = rem >= 0
        if not torch.any(valid):
            return res

        # Add parity check between l and x + y to the mask
        parity_match = (l % 2) == ((x + y) % 2)
        if (not parity_match.all()):
            print("Warning: Some positions have parity mismatch; setting their completions to -inf.")
        valid = valid & parity_match

        shifted_G = self.shifted_self(tx, ty)

        # Process each unique rem value
        for k_val in torch.unique(rem[valid]):
            k_int = int(k_val.item())
            arr = shifted_G.logG[k_int]
            
            # Mask for positions with this k value
            mask = valid & (rem == k_int)
            if not mask.any():
                continue
                
            dxv = dx[mask]
            dyv = dy[mask]
            
            # Compute indices in computational coordinates
            i_num = dxv + dyv + k_int
            j_num = dxv - dyv + k_int
            i_idx = i_num // 2
            j_idx = j_num // 2
            
            # Check parity (must be even for valid lookup)
            parity_ok = ((i_num & 1) == 0) & ((j_num & 1) == 0)
            
            # Check bounds
            in_bounds = parity_ok & (i_idx >= 0) & (j_idx >= 0) & (i_idx < arr.shape[0]) & (j_idx < arr.shape[1])
            
            # Fill results where in bounds
            if in_bounds.any():
                # Create full-size index tensors
                valid_indices = torch.where(mask)[0][in_bounds]
                res[valid_indices] = arr[i_idx[in_bounds], j_idx[in_bounds]]

        return res
    
    def log_completions_multi_target_batch(self, x, y, l, targets):
        """Vectorized log_completions for multiple targets, returning per-target completions.
        
        Computes log_completions for batches of positions to multiple target endpoints.
        Returns the log-sum-exp across targets (marginalizing over intentions).
        
        Args:
            x, y, l: Tensors of same shape containing positions and path lengths
            targets: List of target positions [(tx1, ty1), (tx2, ty2), ...]
            
        Returns:
            Tuple of:
                - log_completions_per_target: Tensor of shape [num_targets, *x.shape]
                - log_completions_marginalized: Tensor of shape x.shape (logsumexp over targets)
        """
        if not self._use_torch:
            raise ValueError("log_completions_multi_target_batch is only available with backend='torch'.")
        
        if not targets:
            raise ValueError("targets list cannot be empty")
        
        device = self.logG[0].device
        dtype = self.logG[0].dtype
        
        # Compute completions to each target
        log_completions_per_target = []
        for target in targets:
            log_comp = self.log_completions_batch(x, y, l, target=target)
            log_completions_per_target.append(log_comp)
        
        # Stack into [num_targets, *x.shape]
        log_completions_per_target = torch.stack(log_completions_per_target, dim=0)
        
        # Marginalize over targets (assuming uniform prior over intentions)
        # log P(path) = logsumexp_i(log P(path | intention_i)) - log(num_intentions)
        log_completions_marginalized = torch.logsumexp(log_completions_per_target, dim=0) - np.log(len(targets))
        
        return log_completions_per_target, log_completions_marginalized

    def _to_float(self, val):
        """Convert NumPy/PyTorch scalar to Python float.
        
        Handles both NumPy arrays and PyTorch tensors uniformly.
        """
        if self._use_torch and hasattr(val, "item"):
            return float(val.item())
        return float(val)
