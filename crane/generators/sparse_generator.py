import torch

class SparseGenerator:
    def __init__(
            self,
            cfg,
            task_type,
            node_binary_dim,
            item_lower,
            item_upper,
            generate_ratio,
            ave_frequency,
            zipf_param_lower,
            zipf_param_upper,
            skew_lower,
            skew_upper
    ):
        self.cfg = cfg
        self.task_type = cfg.task_type
        self.device = torch.device("cpu")              # Output device; used only when returning results
        self._base_device = torch.device("cpu")        # Fixed device for generation and sampling (CPU)

        self.node_binary_dim = int(node_binary_dim)
        self.item_lower = int(item_lower)
        self.item_upper = int(item_upper)
        self.generate_ratio = int(generate_ratio)
        self.ave_frequency = float(ave_frequency)
        self.zipf_param_lower = float(zipf_param_lower)
        self.zipf_param_upper = float(zipf_param_upper)
        self.skew_lower = int(skew_lower)
        self.skew_upper = int(skew_upper)
        self.max_nodes = 1_000_000

        self._test_zip = None

        self._nodes = self._generate_nodes_cpu()
        self._edges, self._order, self._ptr = self._generate_edges_cpu(), None, 0
        self._reshuffle_cpu()

    def set_device(self, device):
        self.device = torch.device(device)

    def _generate_nodes_cpu(self):
        max_possible = 2 ** self.node_binary_dim
        num_nodes = min(self.max_nodes, max_possible - 1)
        idx = torch.arange(1, num_nodes + 1, device=self._base_device, dtype=torch.long)
        shifts = torch.arange(self.node_binary_dim - 1, -1, -1, device=self._base_device, dtype=torch.long)
        bits = ((idx.unsqueeze(1) >> shifts) & 1).to(torch.float32)

        return bits

    def _generate_edges_cpu(self):
        n = self._nodes.shape[0]
        m = max(n * self.generate_ratio, n)
        src = torch.randint(0, n, (m,), device=self._base_device)
        dst = torch.randint(0, n, (m,), device=self._base_device)
        edges = torch.cat([self._nodes[src], self._nodes[dst]], dim=1)
        # Deduplication on CPU to avoid backend inconsistencies
        edges = torch.unique(edges, dim=0)
        return edges.to(torch.float32)

    def _reshuffle_cpu(self):
        self._order = torch.randperm(self._edges.shape[0], device=self._base_device)
        self._ptr = 0

    def _ensure_capacity_cpu(self, item_size):
        if item_size > self._edges.shape[0]:
            self._edges = self._generate_edges_cpu()
            self._reshuffle_cpu()
        if self._ptr + item_size > self._order.shape[0]:
            self._reshuffle_cpu()

    def _sample_items_cpu(self, item_size):
        self._ensure_capacity_cpu(item_size)
        idx = self._order[self._ptr:self._ptr + item_size]
        self._ptr += item_size
        return self._edges[idx]

    def _base_freq_cpu(self, n):
        return torch.ones(n, device=self._base_device, dtype=torch.float32) * self.ave_frequency

    def _apply_skew_cpu(self, y, skew_ratio):
        if skew_ratio >= 1:
            return torch.round(y * skew_ratio)
        else:
            return torch.round(y * skew_ratio) + 1

    def _zipf_counts_cpu(self, zipf_param, size, stream_length):
        x = torch.arange(1, size + 1, device=self._base_device, dtype=torch.float32)
        w = x.pow(-zipf_param)
        w = w / w.sum()
        c = torch.round(w * stream_length)
        p = torch.randperm(size, device=self._base_device)
        return c[p] + 1

    def set_once_zip_param(self, param):
        self._test_zip = float(param)

    def sample_one_support(self, item_size=None, skew_ratio=None, zipf_param=None, shuffle_items=True):
        if item_size is None:
            item_size = int(torch.randint(self.item_lower, self.item_upper, (1,), device=self._base_device).item())

        items = self._sample_items_cpu(item_size)

        # Step 1: Apply skew distribution to overall sample
        y = self._base_freq_cpu(item_size)
        if skew_ratio is None:
            skew_ratio = int(torch.randint(self.skew_lower, self.skew_upper, (1,), device=self._base_device).item())
        y = self._apply_skew_cpu(y, skew_ratio)

        # Step 2: Apply Zipf distribution to edge frequencies
        if zipf_param is None:
            zipf_param = (self.zipf_param_upper - self.zipf_param_lower) * torch.rand(1, device=self._base_device).item() + self.zipf_param_lower
        y = self._zipf_counts_cpu(float(zipf_param), item_size, int(y.sum().item()))
        counts = y.to(torch.long)

        # Step 3: Convert from frequency domain to time domain
        rep_idx = torch.repeat_interleave(torch.arange(item_size, device=self._base_device, dtype=torch.long), counts)
        items_td = items[rep_idx]  # Shape: [sum(counts), 2*node_binary_dim]
        y_td = torch.ones(items_td.shape[0], device=self._base_device, dtype=torch.float32)  # Count=1 per event

        # Step 4: Shuffle order
        if shuffle_items:
            p = torch.randperm(items_td.shape[0], device=self._base_device)
            items_td = items_td[p]
            y_td = y_td[p]

        return items_td.to(self.device), y_td.to(self.device), items, y

    def generate_item(self, num_tasks, item_size=None):
        data = []
        for _ in range(int(num_tasks)):
            support_x, support_y, query_x, query_y = self.sample_one_support(item_size=item_size)
            data.append((support_x, support_y, query_x, query_y))
        return data

    def refresh_base(self, regen_edges=True, regen_nodes=False, reshuffle=True, seed=None):
        if seed is not None:
            torch.manual_seed(int(seed))

        if regen_nodes:
            self._nodes = self._generate_nodes_cpu()
            self._edges = self._generate_edges_cpu()
            if reshuffle:
                self._reshuffle_cpu()
            else:
                self._ptr = 0
            return

        if regen_edges:
            self._edges = self._generate_edges_cpu()

        if reshuffle:
            self._reshuffle_cpu()
        else:
            self._ptr = 0
