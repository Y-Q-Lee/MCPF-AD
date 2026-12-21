import math
import sys
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn import random_projection


class PatchMemoryBank:
    def __init__(
        self,
        f_coreset=0.1,
        coreset_eps=0.9,
        random_state=0,
        norm_mode="scalar",
        dist_method="l2",
        coreset_device="cuda",
        coreset_dtype="fp16",
        distance_device="cuda",
        distance_chunk_size=4096,
        topk_ratio=0.01,
        image_score_method="topk",
        n_reweight=3,
        target_size=None,
        blur=False,
        density_enable=False,
        density_k=16,
        density_alpha=0.25,
        density_tau=-1.0,
        density_eps=1e-6,
        density_chunk_size=1024,
        density_tau_sample_size=4096,
        coreset_selection_method="fps",
        coreset_density_weight=0.25,
        coreset_density_mode="mul",
    ):
        self.f_coreset = f_coreset
        self.coreset_eps = coreset_eps
        self.random_state = random_state

        self.norm_mode = norm_mode
        self.dist_method = dist_method

        self.coreset_device = coreset_device
        self.coreset_dtype = coreset_dtype
        self.distance_device = distance_device
        self.distance_chunk_size = distance_chunk_size

        self.topk_ratio = topk_ratio
        self.image_score_method = image_score_method
        self.n_reweight = n_reweight

        self.target_size = target_size
        self.blur = blur

        self.density_enable = density_enable
        self.density_k = density_k
        self.density_alpha = density_alpha
        self.density_tau = density_tau
        self.density_eps = density_eps
        self.density_chunk_size = density_chunk_size
        self.density_tau_sample_size = density_tau_sample_size

        self.density_tau_value = None
        self.full_density_cache = None
        self.memory_density = None
        self.memory_density_gpu = None

        self.coreset_selection_method = coreset_selection_method
        self.coreset_density_weight = coreset_density_weight
        self.coreset_density_mode = coreset_density_mode
        self.coreset_density_scores = None
        self.coreset_selected_mask = None

        self.patch_lib = []
        self.memory_bank = None
        self.memory_bank_gpu = None

        self.full_patch_lib = None
        self.coreset_projection = None
        self.coreset_min_distances = None
        self.coreset_selected_idx = []
        self.coreset_last_item = None

        self.mean = None
        self.std = None
        self.mean_gpu = None
        self.std_gpu = None
        self.coreset_idx = None

        self.is_fitted = False

        self.check_args()

    def check_args(self):
        if self.norm_mode not in ["scalar", "channel", "none"]:
            raise ValueError("norm_mode must be 'scalar', 'channel', or 'none'.")

        if self.dist_method not in ["l2", "l1", "cos"]:
            raise ValueError("dist_method must be 'l2', 'l1', or 'cos'.")

        if self.coreset_dtype not in ["fp32", "fp16", "bf16"]:
            raise ValueError("coreset_dtype must be 'fp32', 'fp16', or 'bf16'.")

        if self.image_score_method not in ["topk", "max", "reweight"]:
            raise ValueError("image_score_method must be 'topk', 'max', or 'reweight'.")

        if self.density_k < 1:
            raise ValueError("density_k must be >= 1.")

        if self.density_alpha < 0:
            raise ValueError("density_alpha must be >= 0.")

        if self.density_eps <= 0:
            raise ValueError("density_eps must be > 0.")

        if self.density_chunk_size < 1:
            raise ValueError("density_chunk_size must be >= 1.")

        if self.density_tau_sample_size < 1:
            raise ValueError("density_tau_sample_size must be >= 1.")

        if self.coreset_selection_method not in ["fps", "density_fps"]:
            raise ValueError("coreset_selection_method must be 'fps' or 'density_fps'.")

        if self.coreset_density_weight < 0:
            raise ValueError("coreset_density_weight must be >= 0.")

        if self.coreset_density_mode not in ["mul", "add"]:
            raise ValueError("coreset_density_mode must be 'mul' or 'add'.")

    def reset(self):
        self.patch_lib = []
        self.memory_bank = None
        self.memory_bank_gpu = None
        self.full_patch_lib = None
        self.coreset_projection = None
        self.coreset_min_distances = None
        self.coreset_selected_idx = []
        self.coreset_last_item = None
        self.mean = None
        self.std = None
        self.mean_gpu = None
        self.std_gpu = None
        self.coreset_idx = None
        self.density_tau_value = None
        self.full_density_cache = None
        self.memory_density = None
        self.memory_density_gpu = None
        self.coreset_density_scores = None
        self.coreset_selected_mask = None
        self.is_fitted = False

    def feature_map_to_tokens(self, feature_map):
        # [B, C, H, W] -> [B, H*W, C]
        if feature_map.dim() != 4:
            raise ValueError(f"feature_map must be [B, C, H, W], got {tuple(feature_map.shape)}")

        return feature_map.flatten(2).transpose(1, 2).contiguous()

    def add_feature_map(self, feature_map):
        tokens = self.feature_map_to_tokens(feature_map)
        self.add_tokens(tokens)

    def add_tokens(self, tokens):
        if tokens.dim() != 3:
            raise ValueError(f"tokens must be [B, N, C], got {tuple(tokens.shape)}")

        b, n, c = tokens.shape
        tokens = tokens.reshape(b * n, c)

        self.patch_lib.append(tokens.detach().cpu().float())

    def compute_norm_stats(self, patch_lib):
        if self.norm_mode == "none":
            self.mean = None
            self.std = None
            return patch_lib

        if self.norm_mode == "scalar":
            # Same style as CMDIAD: one scalar mean/std for the whole bank.
            self.mean = patch_lib.mean()
            self.std = patch_lib.std().clamp_min(1e-6)
            return (patch_lib - self.mean) / self.std

        if self.norm_mode == "channel":
            # More standard for deep feature banks.
            self.mean = patch_lib.mean(dim=0, keepdim=True)
            self.std = patch_lib.std(dim=0, keepdim=True).clamp_min(1e-6)
            return (patch_lib - self.mean) / self.std

    def normalize_tokens(self, tokens):
        if self.norm_mode == "none":
            return tokens

        if self.mean is None or self.std is None:
            raise RuntimeError("Normalization stats are not fitted yet.")

        return (tokens - self.mean) / self.std

    def normalize_tokens_gpu(self, tokens):
        if self.norm_mode == "none":
            return tokens

        if self.mean_gpu is None or self.std_gpu is None:
            self.prepare_gpu_cache()

        return (tokens - self.mean_gpu.to(dtype=tokens.dtype)) / self.std_gpu.to(dtype=tokens.dtype)

    def prepare_gpu_cache(self):
        if self.memory_bank is None:
            raise RuntimeError("Memory bank is not fitted yet.")

        device = self.resolve_device(self.distance_device)

        self.memory_bank_gpu = self.memory_bank.to(device, non_blocking=True)

        if self.memory_density is not None:
            self.memory_density_gpu = self.memory_density.to(device, non_blocking=True)
        else:
            self.memory_density_gpu = None

        if self.norm_mode == "none":
            self.mean_gpu = None
            self.std_gpu = None
        else:
            self.mean_gpu = self.mean.to(device, non_blocking=True)
            self.std_gpu = self.std.to(device, non_blocking=True)

    def fit(self):
        if len(self.patch_lib) == 0:
            raise RuntimeError("No features have been added to memory bank.")

        patch_lib = torch.cat(self.patch_lib, dim=0).float()
        patch_lib = self.compute_norm_stats(patch_lib)

        self.full_patch_lib = patch_lib.contiguous().cpu()

        if self.density_enable:
            self.full_density_cache = torch.full(
                (self.full_patch_lib.shape[0],),
                float("nan"),
                dtype=torch.float32,
            )
            self.fit_density_tau()

        if self.f_coreset is not None and self.f_coreset < 1:
            self.set_coreset_ratio(self.f_coreset)
        else:
            self.memory_bank = self.full_patch_lib.contiguous().cpu()
            self.coreset_idx = None

            if self.density_enable:
                self.update_active_memory_density()

            self.is_fitted = True
            self.prepare_gpu_cache()

        print(f"Memory bank fitted: {tuple(self.memory_bank.shape)}")
        print(f"Memory bank cached on {self.memory_bank_gpu.device}: {tuple(self.memory_bank_gpu.shape)}")

    def get_coreset_n_select(self, f_coreset):
        n_select = int(float(f_coreset) * self.full_patch_lib.shape[0])
        n_select = max(n_select, 1)
        n_select = min(n_select, self.full_patch_lib.shape[0])

        return n_select

    def prepare_incremental_coreset(self):
        if self.full_patch_lib is None:
            raise RuntimeError("Full patch library is not ready. Call fit() first.")

        if self.coreset_projection is not None:
            return

        z_lib = self.full_patch_lib

        print(f"Fitting random projection. Start dim = {tuple(z_lib.shape)}")

        n_samples = z_lib.shape[0]
        n_features = z_lib.shape[1]

        try:
            target_dim = random_projection.johnson_lindenstrauss_min_dim(
                n_samples=n_samples,
                eps=self.coreset_eps,
            )
        except Exception as e:
            print(f"Could not estimate random projection dimension: {e}")
            target_dim = n_features + 1

        if target_dim >= n_features:
            print(
                f"Skip random projection because target dim {target_dim} "
                f"is not smaller than original dim {n_features}."
            )
            z_proj = z_lib.float().cpu()
        else:
            transformer = random_projection.SparseRandomProjection(
                eps=self.coreset_eps,
                random_state=self.random_state,
            )

            z_proj = transformer.fit_transform(z_lib.cpu().numpy())
            z_proj = torch.from_numpy(z_proj).float()

            print(f"Random projection done. Projected dim = {tuple(z_proj.shape)}")

        device = self.resolve_device(self.coreset_device)
        z_proj = z_proj.to(device)

        if self.coreset_dtype in ["fp16", "bf16"]:
            z_proj = self.cast_for_coreset(z_proj)

        self.coreset_projection = z_proj
        self.coreset_selected_mask = torch.zeros(
            z_proj.shape[0],
            dtype=torch.bool,
            device=z_proj.device,
        )

        if self.coreset_selection_method == "density_fps":
            self.prepare_coreset_density_scores()

    def initialize_incremental_coreset(self):
        if len(self.coreset_selected_idx) > 0:
            return

        self.prepare_incremental_coreset()

        if self.coreset_selection_method == "density_fps":
            if self.coreset_density_scores is None:
                self.prepare_coreset_density_scores()

            select_idx = int(torch.argmax(self.coreset_density_scores).detach().cpu().item())
        else:
            select_idx = 0

        self.coreset_selected_idx = [select_idx]

        if self.coreset_selected_mask is None:
            self.coreset_selected_mask = torch.zeros(
                self.coreset_projection.shape[0],
                dtype=torch.bool,
                device=self.coreset_projection.device,
            )

        self.coreset_selected_mask[select_idx] = True
        self.coreset_last_item = self.coreset_projection[select_idx:select_idx + 1]

        self.coreset_min_distances = self.pairwise_distance_for_coreset(
            self.coreset_projection,
            self.coreset_last_item,
        )

        self.coreset_min_distances[select_idx] = 0

    def extend_incremental_coreset(self, n_select):
        self.initialize_incremental_coreset()

        current_n = len(self.coreset_selected_idx)

        if n_select <= current_n:
            return

        print(f"Extending coreset: {current_n} -> {n_select}")

        for _ in tqdm(
                range(n_select - current_n),
                desc="Extending coreset",
                mininterval=2,
                file=sys.stdout,
        ):
            select_idx = self.select_next_coreset_index()
            select_idx_int = int(select_idx.detach().cpu().item())

            self.coreset_selected_idx.append(select_idx_int)

            if self.coreset_selected_mask is not None:
                self.coreset_selected_mask[select_idx_int] = True

            self.coreset_last_item = self.coreset_projection[select_idx_int:select_idx_int + 1]

            distances = self.pairwise_distance_for_coreset(
                self.coreset_projection,
                self.coreset_last_item,
            )

            self.coreset_min_distances = torch.minimum(
                distances,
                self.coreset_min_distances,
            )

            self.coreset_min_distances[select_idx_int] = 0

    def set_coreset_ratio(self, f_coreset):
        if self.full_patch_lib is None:
            raise RuntimeError("Full patch library is not ready. Call fit() first.")

        self.f_coreset = float(f_coreset)

        if self.f_coreset >= 1:
            self.memory_bank = self.full_patch_lib.contiguous().cpu()
            self.coreset_idx = None
            self.coreset_projection = None
            self.coreset_min_distances = None
            self.coreset_last_item = None
            self.coreset_density_scores = None
            self.coreset_selected_mask = None
        else:
            n_select = self.get_coreset_n_select(self.f_coreset)

            print(
                f"Setting coreset ratio {self.f_coreset}: "
                f"{self.full_patch_lib.shape[0]} -> {n_select}"
            )

            self.extend_incremental_coreset(n_select)

            self.coreset_idx = torch.tensor(
                self.coreset_selected_idx[:n_select],
                dtype=torch.long,
            )

            self.memory_bank = self.full_patch_lib[self.coreset_idx].contiguous().cpu()

        if self.density_enable:
            self.update_active_memory_density()

        self.memory_bank_gpu = None
        self.memory_density_gpu = None
        self.mean_gpu = None
        self.std_gpu = None
        self.is_fitted = True
        self.prepare_gpu_cache()

        print(f"Active memory bank: {tuple(self.memory_bank.shape)}")

    def resolve_device(self, device_name):
        if device_name == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def cast_for_coreset(self, x):
        if self.coreset_dtype == "fp16":
            return x.half()
        if self.coreset_dtype == "bf16":
            return x.bfloat16()
        return x.float()

    def get_coreset_idx_randomp(self, z_lib, n=1000, eps=0.9):
        # Random projection must run on CPU because sklearn receives numpy.
        print(f"Fitting random projection. Start dim = {tuple(z_lib.shape)}")

        n_samples = z_lib.shape[0]
        n_features = z_lib.shape[1]

        try:
            target_dim = random_projection.johnson_lindenstrauss_min_dim(
                n_samples=n_samples,
                eps=eps,
            )
        except Exception as e:
            print(f"Could not estimate random projection dimension: {e}")
            target_dim = n_features + 1

        if target_dim >= n_features:
            print(
                f"Skip random projection because target dim {target_dim} "
                f"is not smaller than original dim {n_features}."
            )
            z_proj = z_lib.float().cpu()
        else:
            transformer = random_projection.SparseRandomProjection(
                eps=eps,
                random_state=self.random_state,
            )

            z_proj = transformer.fit_transform(z_lib.cpu().numpy())
            z_proj = torch.from_numpy(z_proj).float()

            print(f"Random projection done. Projected dim = {tuple(z_proj.shape)}")

        device = self.resolve_device(self.coreset_device)

        z_proj = z_proj.to(device)

        if self.coreset_dtype in ["fp16", "bf16"]:
            z_proj = self.cast_for_coreset(z_proj)

        select_idx = 0
        last_item = z_proj[select_idx:select_idx + 1]
        coreset_idx = [torch.tensor(select_idx)]

        min_distances = self.pairwise_distance_for_coreset(z_proj, last_item)

        for _ in tqdm(range(n - 1), desc="Extracting coreset", mininterval=2, file=sys.stdout):
            distances = self.pairwise_distance_for_coreset(z_proj, last_item)
            min_distances = torch.minimum(distances, min_distances)

            select_idx = torch.argmax(min_distances)
            last_item = z_proj[select_idx:select_idx + 1]
            min_distances[select_idx] = 0

            coreset_idx.append(select_idx.detach().cpu())

        return torch.stack(coreset_idx).long()

    def pairwise_distance_for_coreset(self, x, y):
        if self.dist_method == "l2":
            dist = torch.linalg.norm(x - y, dim=1, keepdim=True)
        elif self.dist_method == "l1":
            dist = torch.linalg.norm(x - y, dim=1, keepdim=True, ord=1)
        elif self.dist_method == "cos":
            x_n = F.normalize(x.float(), p=2, dim=1)
            y_n = F.normalize(y.float(), p=2, dim=1)
            dist = 1.0 - torch.sum(x_n * y_n, dim=1, keepdim=True)
        else:
            raise ValueError("Unsupported dist_method.")

        return dist

    def calculate_dist(self, tokens, memory_bank, chunk_size=None):
        # Return [N_test, N_memory].
        if chunk_size is None:
            chunk_size = self.distance_chunk_size

        all_dist = []

        if self.dist_method == "cos":
            memory_bank = F.normalize(memory_bank.float(), p=2, dim=1)

        for start in range(0, tokens.shape[0], chunk_size):
            end = min(start + chunk_size, tokens.shape[0])
            chunk = tokens[start:end]

            if self.dist_method == "l2":
                dist = torch.cdist(chunk, memory_bank, p=2)
            elif self.dist_method == "l1":
                dist = torch.cdist(chunk, memory_bank, p=1)
            elif self.dist_method == "cos":
                chunk = F.normalize(chunk.float(), p=2, dim=1)
                dist = 1.0 - torch.mm(chunk, memory_bank.t())
            else:
                raise ValueError("Unsupported dist_method.")

            all_dist.append(dist.cpu())

        return torch.cat(all_dist, dim=0)

    def get_active_memory_indices(self):
        if self.coreset_idx is None:
            return torch.arange(self.full_patch_lib.shape[0], dtype=torch.long)

        return self.coreset_idx.long().cpu()

    def calculate_knn_distances_to_full(self, queries, k):
        if self.full_patch_lib is None:
            raise RuntimeError("Full patch library is not ready.")

        device = self.resolve_device(self.distance_device)

        full_bank = self.full_patch_lib.to(device, non_blocking=True).float()
        queries = queries.to(device, non_blocking=True).float()

        if self.dist_method == "cos":
            full_bank = F.normalize(full_bank, p=2, dim=1)

        k = min(k, full_bank.shape[0])
        all_knn_dist = []

        for start in range(0, queries.shape[0], self.density_chunk_size):
            end = min(start + self.density_chunk_size, queries.shape[0])
            chunk = queries[start:end]

            if self.dist_method == "l2":
                dist = torch.cdist(chunk, full_bank, p=2)
            elif self.dist_method == "l1":
                dist = torch.cdist(chunk, full_bank, p=1)
            elif self.dist_method == "cos":
                chunk = F.normalize(chunk, p=2, dim=1)
                dist = 1.0 - torch.mm(chunk, full_bank.t())
            else:
                raise ValueError("Unsupported dist_method.")

            knn_dist = torch.topk(dist, k=k, dim=1, largest=False).values
            all_knn_dist.append(knn_dist.detach().cpu())

            del dist
            del knn_dist

        return torch.cat(all_knn_dist, dim=0)

    def fit_density_tau(self, force=False):
        if not self.density_enable and not force:
            return

        if self.density_tau is not None and self.density_tau > 0:
            self.density_tau_value = float(self.density_tau)
            return

        n_total = self.full_patch_lib.shape[0]
        n_sample = min(int(self.density_tau_sample_size), n_total)

        generator = torch.Generator()
        generator.manual_seed(int(self.random_state))

        sample_idx = torch.randperm(n_total, generator=generator)[:n_sample]
        sample_queries = self.full_patch_lib[sample_idx]

        k = min(int(self.density_k) + 1, n_total)
        knn_dist = self.calculate_knn_distances_to_full(sample_queries, k=k)

        if knn_dist.shape[1] > 1:
            neighbor_dist = knn_dist[:, 1:]
        else:
            neighbor_dist = knn_dist

        reference_dist = neighbor_dist[:, -1]
        reference_dist = reference_dist[torch.isfinite(reference_dist)]
        reference_dist = reference_dist[reference_dist > 0]

        if reference_dist.numel() == 0:
            self.density_tau_value = 1.0
        else:
            self.density_tau_value = float(torch.median(reference_dist).item())
            self.density_tau_value = max(self.density_tau_value, float(self.density_eps))

        print(f"Density tau fitted: {self.density_tau_value:.6g}")

    def compute_density_for_indices(self, indices, force=False):
        if not self.density_enable and not force:
            return None

        if self.full_patch_lib is None:
            raise RuntimeError("Full patch library is not ready.")

        if self.density_tau_value is None:
            self.fit_density_tau(force=force)

        indices = indices.long().cpu()
        queries = self.full_patch_lib[indices]

        n_total = self.full_patch_lib.shape[0]
        k = min(int(self.density_k) + 1, n_total)

        knn_dist = self.calculate_knn_distances_to_full(queries, k=k)

        if knn_dist.shape[1] > 1:
            neighbor_dist = knn_dist[:, 1:]
        else:
            neighbor_dist = knn_dist

        tau = max(float(self.density_tau_value), float(self.density_eps))
        density = torch.exp(-((neighbor_dist.float() / tau) ** 2)).sum(dim=1)
        density = density.clamp_min(float(self.density_eps))

        return density.float().cpu()

    def robust_normalize_density(self, density):
        density = density.float()
        density = torch.log1p(density)

        finite_mask = torch.isfinite(density)

        if finite_mask.sum().item() == 0:
            return torch.zeros_like(density)

        finite_density = density[finite_mask]

        lo = torch.quantile(finite_density, 0.01)
        hi = torch.quantile(finite_density, 0.99)

        denom = (hi - lo).clamp_min(float(self.density_eps))
        density_score = (density - lo) / denom
        density_score = torch.clamp(density_score, min=0.0, max=1.0)

        return density_score

    def prepare_coreset_density_scores(self):
        if self.coreset_density_scores is not None:
            return

        if self.full_patch_lib is None:
            raise RuntimeError("Full patch library is not ready.")

        n_total = self.full_patch_lib.shape[0]

        if self.full_density_cache is None:
            self.full_density_cache = torch.full(
                (n_total,),
                float("nan"),
                dtype=torch.float32,
            )

        all_idx = torch.arange(n_total, dtype=torch.long)
        missing_mask = ~torch.isfinite(self.full_density_cache)

        if missing_mask.any():
            missing_idx = all_idx[missing_mask]

            print(
                f"Computing full density cache for density-FPS: "
                f"{missing_idx.numel()} / {n_total} patches"
            )

            missing_density = self.compute_density_for_indices(
                missing_idx,
                force=True,
            )

            self.full_density_cache[missing_idx] = missing_density

        density_score = self.robust_normalize_density(self.full_density_cache)

        device = self.resolve_device(self.coreset_device)
        self.coreset_density_scores = density_score.to(device, non_blocking=True)

        stats = self.coreset_density_scores.detach().float().cpu()

        print(
            f"Density-FPS score cache ready: "
            f"min={stats.min().item():.6g}, "
            f"p50={torch.quantile(stats, 0.5).item():.6g}, "
            f"p95={torch.quantile(stats, 0.95).item():.6g}, "
            f"max={stats.max().item():.6g}"
        )

    def select_next_coreset_index(self):
        if self.coreset_selection_method == "fps":
            return torch.argmax(self.coreset_min_distances)

        if self.coreset_selection_method == "density_fps":
            if self.coreset_density_scores is None:
                self.prepare_coreset_density_scores()

            dist_score = self.coreset_min_distances.float().reshape(-1)
            max_dist = dist_score.max().clamp_min(float(self.density_eps))
            dist_score = dist_score / max_dist

            density_score = self.coreset_density_scores.float().reshape(-1)
            beta = float(self.coreset_density_weight)

            if self.coreset_density_mode == "mul":
                score = dist_score * (1.0 + beta * density_score)
            elif self.coreset_density_mode == "add":
                score = dist_score + beta * density_score
            else:
                raise ValueError("Unsupported coreset_density_mode.")

            if self.coreset_selected_mask is not None:
                score[self.coreset_selected_mask] = -float("inf")

            return torch.argmax(score)

        raise ValueError("Unsupported coreset_selection_method.")


    def update_active_memory_density(self):
        if not self.density_enable:
            self.memory_density = None
            self.memory_density_gpu = None
            return

        active_idx = self.get_active_memory_indices()

        if self.full_density_cache is None:
            self.full_density_cache = torch.full(
                (self.full_patch_lib.shape[0],),
                float("nan"),
                dtype=torch.float32,
            )

        cached = self.full_density_cache[active_idx]
        missing_mask = ~torch.isfinite(cached)

        if missing_mask.any():
            missing_idx = active_idx[missing_mask]
            print(f"Computing density for {missing_idx.numel()} active memory patches")
            missing_density = self.compute_density_for_indices(missing_idx)
            self.full_density_cache[missing_idx] = missing_density

        self.memory_density = self.full_density_cache[active_idx].contiguous().cpu()

        stats = self.memory_density.float()
        print(
            f"Active memory density: "
            f"min={stats.min().item():.6g}, "
            f"mean={stats.mean().item():.6g}, "
            f"max={stats.max().item():.6g}"
        )

    def apply_density_calibration(self, min_dist, min_idx):
        if not self.density_enable:
            return min_dist, None

        if self.memory_density_gpu is None:
            self.prepare_gpu_cache()

        nearest_density = self.memory_density_gpu[min_idx].to(device=min_dist.device, dtype=min_dist.dtype)
        density_scale = nearest_density.clamp_min(float(self.density_eps)).pow(float(self.density_alpha))
        calibrated_dist = min_dist / density_scale.clamp_min(float(self.density_eps))

        return calibrated_dist, nearest_density

    def calculate_dist_gpu(self, tokens, memory_bank):
        if self.dist_method == "l2":
            return torch.cdist(tokens.float(), memory_bank.float(), p=2)

        if self.dist_method == "l1":
            return torch.cdist(tokens.float(), memory_bank.float(), p=1)

        if self.dist_method == "cos":
            tokens = F.normalize(tokens.float(), p=2, dim=1)
            memory_bank = F.normalize(memory_bank.float(), p=2, dim=1)
            return 1.0 - torch.mm(tokens, memory_bank.t())

        raise ValueError("Unsupported dist_method.")

    def score_feature_map(self, feature_map):
        result = self.score_feature_map_batch(feature_map)

        if result["image_score"].numel() != 1:
            raise ValueError("score_feature_map expects batch size 1. Use score_feature_map_batch for batch input.")

        return {
            "image_score": result["image_score"][0],
            "score_map": result["score_map"][0, 0],
            "patch_scores": result["patch_scores"][0],
            "nearest_indices": result["nearest_indices"][0],
        }

    def score_tokens_batch(self, tokens, grid_size):
        if not self.is_fitted:
            raise RuntimeError("Memory bank is not fitted yet. Call fit() first.")

        if self.memory_bank_gpu is None:
            self.prepare_gpu_cache()

        if tokens.dim() != 3:
            raise ValueError(f"tokens must be [B, N, C], got {tuple(tokens.shape)}")

        if grid_size is None:
            raise ValueError("grid_size is required to reshape patch scores into a score map.")

        b, n, c = tokens.shape
        h, w = grid_size

        if h * w != n:
            raise ValueError(f"grid_size {grid_size} does not match token count {n}.")

        tokens = tokens.detach()
        tokens = self.normalize_tokens_gpu(tokens)

        flat_tokens = tokens.reshape(b * n, c)
        memory_bank = self.memory_bank_gpu

        dist = self.calculate_dist_gpu(flat_tokens, memory_bank)
        raw_min_dist, min_idx = torch.min(dist, dim=1)

        min_dist, nearest_density = self.apply_density_calibration(
            min_dist=raw_min_dist,
            min_idx=min_idx,
        )

        raw_min_dist = raw_min_dist.view(b, n)
        min_dist = min_dist.view(b, n)
        min_idx = min_idx.view(b, n)

        if nearest_density is not None:
            nearest_density = nearest_density.view(b, n)

        score_map = min_dist.view(b, 1, h, w)

        if self.target_size is not None:
            score_map = F.interpolate(
                score_map,
                size=self.target_size,
                mode="bilinear",
                align_corners=False,
            )

        if self.blur:
            score_map = self.gaussian_blur(score_map)

        if self.image_score_method == "reweight":
            image_score = self.compute_reweighted_score_batch(
                tokens=tokens,
                min_dist=min_dist,
                min_idx=min_idx,
            )
        else:
            image_score = self.image_score_from_map(score_map)

        output = {
            "image_score": image_score.detach().cpu(),
            "score_map": score_map.detach().cpu(),
            "patch_scores": min_dist.detach().cpu(),
            "raw_patch_scores": raw_min_dist.detach().cpu(),
            "nearest_indices": min_idx.detach().cpu(),
        }

        if nearest_density is not None:
            output["nearest_densities"] = nearest_density.detach().cpu()

        return output

    def score_feature_map_batch(self, feature_map):
        tokens = self.feature_map_to_tokens(feature_map)
        grid_size = feature_map.shape[-2:]
        return self.score_tokens_batch(tokens, grid_size=grid_size)

    def image_score_from_map(self, score_map):
        b = score_map.shape[0]
        flat = score_map.reshape(b, -1)

        if self.image_score_method == "max":
            return flat.max(dim=1).values

        if self.image_score_method == "topk":
            if self.topk_ratio is None or self.topk_ratio <= 0:
                return flat.max(dim=1).values

            k = int(math.ceil(flat.shape[1] * self.topk_ratio))
            k = max(k, 1)

            return torch.topk(flat, k=k, dim=1, largest=True).values.mean(dim=1)

        raise ValueError("Unsupported image_score_method.")

    def compute_reweighted_score(self, tokens_cpu, min_dist_cpu, min_idx_cpu):
        # CMDIAD-style nearest-neighbor reweighting.
        # tokens_cpu: [N, C], normalized test tokens.
        # min_dist_cpu: [N], nearest distance from each test token to memory bank.
        # min_idx_cpu: [N], nearest memory-bank index for each test token.
        s_idx = torch.argmax(min_dist_cpu)
        s_star = min_dist_cpu[s_idx]

        m_test = tokens_cpu[s_idx:s_idx + 1]
        m_star_idx = min_idx_cpu[s_idx].item()
        m_star = self.memory_bank[m_star_idx:m_star_idx + 1]

        device = self.resolve_device(self.distance_device)

        m_test = m_test.to(device)
        m_star = m_star.to(device)
        memory_bank = self.memory_bank.to(device)

        w_dist = self.calculate_dist(
            m_star,
            memory_bank,
            chunk_size=self.distance_chunk_size,
        )

        k = min(self.n_reweight, memory_bank.shape[0])
        _, nn_idx = torch.topk(w_dist, k=k, largest=False)

        nn_idx = nn_idx[0].long().cpu()

        # CMDIAD excludes the first neighbor because it is m_star itself.
        if len(nn_idx) > 1:
            neighbor_idx = nn_idx[1:]
        else:
            neighbor_idx = nn_idx

        neighbors = self.memory_bank[neighbor_idx].to(device)

        m_star_knn = torch.linalg.norm(m_test - neighbors, dim=1)

        d = torch.sqrt(torch.tensor(tokens_cpu.shape[1], dtype=torch.float32, device=device))

        s_star_device = s_star.to(device).float()
        m_star_knn = m_star_knn.float()

        denom = torch.sum(torch.exp(m_star_knn / d)).clamp_min(1e-12)
        weight = 1.0 - (torch.exp(s_star_device / d) / denom)

        score = weight * s_star_device
        return score.detach().cpu()

    def compute_reweighted_score_batch(self, tokens, min_dist, min_idx):
        b, n, c = tokens.shape
        memory_bank = self.memory_bank_gpu

        s_idx = torch.argmax(min_dist, dim=1)
        batch_idx = torch.arange(b, device=tokens.device)

        s_star = min_dist[batch_idx, s_idx]
        m_test = tokens[batch_idx, s_idx]

        m_star_idx = min_idx[batch_idx, s_idx]
        m_star = memory_bank[m_star_idx]

        w_dist = self.calculate_dist_gpu(m_star, memory_bank)

        k = min(self.n_reweight, memory_bank.shape[0])
        _, nn_idx = torch.topk(w_dist, k=k, dim=1, largest=False)

        if k > 1:
            neighbor_idx = nn_idx[:, 1:]
        else:
            neighbor_idx = nn_idx

        neighbors = memory_bank[neighbor_idx]

        m_test = m_test.unsqueeze(1)
        m_star_knn = torch.linalg.norm(m_test.float() - neighbors.float(), dim=2)

        d = torch.sqrt(torch.tensor(c, dtype=torch.float32, device=tokens.device))

        denom = torch.sum(torch.exp(m_star_knn / d), dim=1).clamp_min(1e-12)
        weight = 1.0 - (torch.exp(s_star.float() / d) / denom)

        return weight * s_star.float()

    def gaussian_blur(self, score_map):
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0],
             [2.0, 4.0, 2.0],
             [1.0, 2.0, 1.0]],
            device=score_map.device,
            dtype=score_map.dtype,
        )

        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, 3, 3)

        return F.conv2d(score_map, kernel, padding=1)

    def save(self, path):
        state = {
            "memory_bank": self.memory_bank,
            "mean": self.mean,
            "std": self.std,
            "coreset_idx": self.coreset_idx,
            "f_coreset": self.f_coreset,
            "coreset_eps": self.coreset_eps,
            "random_state": self.random_state,
            "norm_mode": self.norm_mode,
            "dist_method": self.dist_method,
            "coreset_device": self.coreset_device,
            "coreset_dtype": self.coreset_dtype,
            "distance_device": self.distance_device,
            "distance_chunk_size": self.distance_chunk_size,
            "topk_ratio": self.topk_ratio,
            "image_score_method": self.image_score_method,
            "n_reweight": self.n_reweight,
            "target_size": self.target_size,
            "blur": self.blur,
            "density_enable": self.density_enable,
            "density_k": self.density_k,
            "density_alpha": self.density_alpha,
            "density_tau": self.density_tau,
            "density_eps": self.density_eps,
            "density_chunk_size": self.density_chunk_size,
            "density_tau_sample_size": self.density_tau_sample_size,
            "density_tau_value": self.density_tau_value,
            "full_density_cache": self.full_density_cache,
            "memory_density": self.memory_density,
            "coreset_selection_method": self.coreset_selection_method,
            "coreset_density_weight": self.coreset_density_weight,
            "coreset_density_mode": self.coreset_density_mode,
        }

        torch.save(state, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu")

        self.memory_bank = state["memory_bank"]
        self.mean = state["mean"]
        self.std = state["std"]
        self.coreset_idx = state["coreset_idx"]

        self.f_coreset = state["f_coreset"]
        self.coreset_eps = state["coreset_eps"]
        self.random_state = state["random_state"]
        self.norm_mode = state["norm_mode"]
        self.dist_method = state["dist_method"]

        self.coreset_device = state.get("coreset_device", "cuda")
        self.coreset_dtype = state.get("coreset_dtype", "fp16")
        self.distance_device = state.get("distance_device", "cuda")
        self.distance_chunk_size = state.get("distance_chunk_size", 4096)

        self.topk_ratio = state.get("topk_ratio", 0.01)
        self.image_score_method = state.get("image_score_method", "topk")
        self.n_reweight = state.get("n_reweight", 3)

        self.target_size = state.get("target_size", None)
        self.blur = state.get("blur", False)

        self.density_enable = state.get("density_enable", False)
        self.density_k = state.get("density_k", 16)
        self.density_alpha = state.get("density_alpha", 0.25)
        self.density_tau = state.get("density_tau", -1.0)
        self.density_eps = state.get("density_eps", 1e-6)
        self.density_chunk_size = state.get("density_chunk_size", 1024)
        self.density_tau_sample_size = state.get("density_tau_sample_size", 4096)
        self.density_tau_value = state.get("density_tau_value", None)
        self.full_density_cache = state.get("full_density_cache", None)
        self.memory_density = state.get("memory_density", None)
        self.memory_density_gpu = None

        self.coreset_selection_method = state.get("coreset_selection_method", "fps")
        self.coreset_density_weight = state.get("coreset_density_weight", 0.25)
        self.coreset_density_mode = state.get("coreset_density_mode", "mul")
        self.coreset_density_scores = None

        self.is_fitted = True


class CFRKeyValueMemoryBank:
    def __init__(
        self,
        f_coreset=0.1,
        coreset_eps=0.9,
        random_state=0,
        coreset_device="cuda",
        coreset_dtype="fp32",
        distance_device="cuda",
        distance_chunk_size=4096,
    ):
        self.f_coreset = f_coreset
        self.coreset_eps = coreset_eps
        self.random_state = random_state

        self.coreset_device = coreset_device
        self.coreset_dtype = coreset_dtype
        self.distance_device = distance_device
        self.distance_chunk_size = distance_chunk_size

        self.key_buffer = []
        self.value_buffer = []

        self.full_keys = None
        self.full_values = None

        self.keys = None
        self.values = None

        self.keys_gpu = None
        self.values_gpu = None

        self.coreset_idx = None
        self.is_fitted = False

    def resolve_device(self, device_name):
        if device_name == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    def add_tokens(self, keys, values):
        if keys.dim() != 3:
            raise ValueError(
                f"keys must be [B, N, C], got {tuple(keys.shape)}"
            )

        if values.dim() != 3:
            raise ValueError(
                f"values must be [B, N, C], got {tuple(values.shape)}"
            )

        if keys.shape[:2] != values.shape[:2]:
            raise ValueError(
                "keys and values must have matching batch and patch dimensions."
            )

        flat_keys = keys.reshape(
            -1,
            keys.shape[-1],
        )

        flat_values = values.reshape(
            -1,
            values.shape[-1],
        )

        self.key_buffer.append(
            flat_keys.detach().cpu().float()
        )

        self.value_buffer.append(
            flat_values.detach().cpu().float()
        )

    def fit(self):
        if len(self.key_buffer) == 0:
            raise RuntimeError(
                "No CFR key/value features were added."
            )

        self.full_keys = torch.cat(
            self.key_buffer,
            dim=0,
        ).contiguous()

        self.full_values = torch.cat(
            self.value_buffer,
            dim=0,
        ).contiguous()

        if self.full_keys.shape[0] != self.full_values.shape[0]:
            raise RuntimeError(
                "CFR key/value memory sizes do not match."
            )

        selector = PatchMemoryBank(
            f_coreset=self.f_coreset,
            coreset_eps=self.coreset_eps,
            random_state=self.random_state,
            norm_mode="none",
            dist_method="cos",
            coreset_device=self.coreset_device,
            coreset_dtype=self.coreset_dtype,
            distance_device=self.distance_device,
            distance_chunk_size=self.distance_chunk_size,
            image_score_method="max",
            target_size=None,
            blur=False,
            density_enable=False,
            coreset_selection_method="fps",
        )

        selector.add_tokens(
            self.full_keys.unsqueeze(0)
        )

        selector.fit()

        if selector.coreset_idx is None:
            self.coreset_idx = torch.arange(
                self.full_keys.shape[0],
                dtype=torch.long,
            )
        else:
            self.coreset_idx = selector.coreset_idx.long()

        self.keys = self.full_keys[
            self.coreset_idx
        ].contiguous()

        self.values = self.full_values[
            self.coreset_idx
        ].contiguous()

        self.key_buffer = []
        self.value_buffer = []

        self.is_fitted = True
        self.prepare_gpu_cache()

        print(
            f"CFR KV memory bank fitted: "
            f"keys={tuple(self.keys.shape)}, "
            f"values={tuple(self.values.shape)}"
        )

    def prepare_gpu_cache(self):
        if not self.is_fitted:
            raise RuntimeError(
                "CFR memory bank is not fitted."
            )

        device = self.resolve_device(
            self.distance_device
        )

        self.keys_gpu = self.keys.to(
            device,
            non_blocking=True,
        )

        self.values_gpu = self.values.to(
            device,
            non_blocking=True,
        )

    def get_banks(self):
        if not self.is_fitted:
            raise RuntimeError(
                "CFR memory bank is not fitted."
            )

        if self.keys_gpu is None or self.values_gpu is None:
            self.prepare_gpu_cache()

        return self.keys_gpu, self.values_gpu

    def cosine_distance_to_values(self, query):
        if not self.is_fitted:
            raise RuntimeError(
                "CFR memory bank is not fitted."
            )

        if query.dim() != 2:
            raise ValueError(
                f"query must be [N, C], got {tuple(query.shape)}"
            )

        if self.values_gpu is None:
            self.prepare_gpu_cache()

        query = query.to(
            self.values_gpu.device,
            non_blocking=True,
        )

        query = F.normalize(
            query.float(),
            p=2,
            dim=-1,
        )

        values = F.normalize(
            self.values_gpu.float(),
            p=2,
            dim=-1,
        )

        min_distance_chunks = []
        nearest_index_chunks = []

        for start in range(
            0,
            query.shape[0],
            self.distance_chunk_size,
        ):
            end = min(
                start + self.distance_chunk_size,
                query.shape[0],
            )

            query_chunk = query[start:end]

            similarity = torch.mm(
                query_chunk,
                values.t(),
            )

            max_similarity, nearest_idx = torch.max(
                similarity,
                dim=1,
            )

            min_distance = 1.0 - max_similarity

            min_distance_chunks.append(
                min_distance
            )

            nearest_index_chunks.append(
                nearest_idx
            )

        return (
            torch.cat(min_distance_chunks, dim=0),
            torch.cat(nearest_index_chunks, dim=0),
        )

    def retrieve_topk(
        self,
        query,
        k=3,
        chunk_size=4096,
    ):
        if not self.is_fitted:
            raise RuntimeError(
                "CFR memory bank is not fitted."
            )

        if self.keys_gpu is None or self.values_gpu is None:
            self.prepare_gpu_cache()

        query = query.to(
            self.keys_gpu.device,
            non_blocking=True,
        )

        query_norm = F.normalize(
            query.float(),
            p=2,
            dim=-1,
        )

        keys_norm = F.normalize(
            self.keys_gpu.float(),
            p=2,
            dim=-1,
        )

        k = min(
            max(int(k), 1),
            self.keys_gpu.shape[0],
        )

        if chunk_size is None or chunk_size <= 0:
            chunk_size = query.shape[0]

        score_chunks = []
        key_chunks = []
        value_chunks = []

        for start in range(
            0,
            query.shape[0],
            chunk_size,
        ):
            end = min(
                start + chunk_size,
                query.shape[0],
            )

            similarity = torch.mm(
                query_norm[start:end],
                keys_norm.t(),
            )

            topk_scores, topk_idx = torch.topk(
                similarity,
                k=k,
                dim=1,
                largest=True,
            )

            score_chunks.append(
                topk_scores
            )

            key_chunks.append(
                self.keys_gpu[topk_idx]
            )

            value_chunks.append(
                self.values_gpu[topk_idx]
            )

        return (
            torch.cat(score_chunks, dim=0),
            torch.cat(key_chunks, dim=0),
            torch.cat(value_chunks, dim=0),
        )

    def save(self, path):
        state = {
            "keys": self.keys,
            "values": self.values,
            "coreset_idx": self.coreset_idx,
            "f_coreset": self.f_coreset,
            "coreset_eps": self.coreset_eps,
            "random_state": self.random_state,
        }

        torch.save(state, path)