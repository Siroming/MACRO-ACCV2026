import numpy as np
from torch.utils.data import Dataset


class MixedDataset(Dataset):
    """Mix training datasets with fixed sampling weights.

    Child datasets use training=True and handle their own augmentation and
    random image sampling. This wrapper selects the child dataset for each
    global training index.
    """

    def __init__(
        self,
        datasets,
        sampling_weights=None,
        n_iter=None,
        training=True,
        seed=0,
        batch_size=None,
        homogeneous_batches=False,
        report_count_scale=1,
    ):
        super().__init__()

        if not datasets:
            raise ValueError("MixedDataset requires at least one child dataset")

        self.datasets = list(datasets)
        self.training = bool(training)
        self.seed = int(seed)
        self.base_seed = int(seed)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.homogeneous_batches = bool(homogeneous_batches)
        self.report_count_scale = int(max(1, report_count_scale))

        self.dataset_names = [str(getattr(ds, "name", type(ds).__name__)).lower() for ds in self.datasets]
        self.name = "+".join(self.dataset_names)
        self.dataset_image_counts = [self._dataset_image_count(ds) for ds in self.datasets]

        if any(count <= 0 for count in self.dataset_image_counts):
            details = ", ".join(
                f"{name}={count}" for name, count in zip(self.dataset_names, self.dataset_image_counts)
            )
            raise ValueError(f"MixedDataset child dataset has no available images: {details}")

        self.sampling_weights = self._normalize_weights(sampling_weights, len(self.datasets))
        self.current_sampling_weights = list(self.sampling_weights)
        self.current_epoch = 0

        if self.training:
            if n_iter is None or int(n_iter) <= 0:
                raise ValueError("MixedDataset training mode requires a positive n_iter")
            self.n_iter = int(n_iter)
            self.sample_dataset_indices = None
            self.sample_counts = None
            self.batch_dataset_indices = None
            self.set_epoch(0)
        else:
            self.n_iter = None
            self.sample_dataset_indices = None
            self.sample_counts = None
            self.batch_dataset_indices = None
            self.cumulative_lengths = np.cumsum([len(ds) for ds in self.datasets]).tolist()

    @staticmethod
    def _dataset_image_count(dataset):
        imagenames = getattr(dataset, "imagenames", None)
        if imagenames is not None:
            return len(imagenames)
        return len(dataset)

    @staticmethod
    def _normalize_weights(weights, num_datasets):
        if weights is None:
            weights = [1.0] * num_datasets
        weights = np.asarray(list(weights), dtype=np.float64)
        if weights.shape[0] != num_datasets:
            raise ValueError(
                f"Expected {num_datasets} sampling weights, got {weights.shape[0]}"
            )
        if np.any(weights <= 0):
            raise ValueError(f"All train_mix_ratio values must be > 0, got {weights.tolist()}")
        return (weights / weights.sum()).tolist()


    @staticmethod
    def _build_sample_indices(n_iter, weights, seed):
        probs = np.asarray(weights, dtype=np.float64)
        raw_counts = probs * int(n_iter)
        counts = np.floor(raw_counts).astype(np.int64)

        remainder = int(n_iter - counts.sum())
        if remainder > 0:
            fractional = raw_counts - counts
            order = np.argsort(-fractional)
            for dataset_idx in order[:remainder]:
                counts[dataset_idx] += 1

        schedule = np.concatenate(
            [np.full(count, idx, dtype=np.int64) for idx, count in enumerate(counts) if count > 0],
            axis=0,
        )
        rng = np.random.default_rng(seed)
        rng.shuffle(schedule)

        return schedule.tolist(), counts.tolist()

    @staticmethod
    def _build_batch_indices(num_batches, weights, seed):
        probs = np.asarray(weights, dtype=np.float64)
        raw_counts = probs * int(num_batches)
        counts = np.floor(raw_counts).astype(np.int64)

        remainder = int(num_batches - counts.sum())
        if remainder > 0:
            fractional = raw_counts - counts
            order = np.argsort(-fractional)
            for dataset_idx in order[:remainder]:
                counts[dataset_idx] += 1

        schedule = np.concatenate(
            [np.full(count, idx, dtype=np.int64) for idx, count in enumerate(counts) if count > 0],
            axis=0,
        )
        rng = np.random.default_rng(seed)
        rng.shuffle(schedule)
        return schedule.tolist(), counts.tolist()

    def set_epoch(self, epoch):
        if not self.training:
            return

        self.current_epoch = int(epoch)
        self.current_sampling_weights = list(self.sampling_weights)
        schedule_seed = int(self.base_seed + epoch)
        if self.homogeneous_batches:
            if self.batch_size is None or self.batch_size <= 0:
                raise ValueError("MixedDataset homogeneous_batches=True requires a positive batch_size")
            if self.n_iter % self.batch_size != 0:
                raise ValueError(
                    f"MixedDataset n_iter={self.n_iter} must be divisible by batch_size={self.batch_size} "
                    "when homogeneous_batches=True"
                )
            num_batches = self.n_iter // self.batch_size
            self.batch_dataset_indices, batch_counts = self._build_batch_indices(
                num_batches=num_batches,
                weights=self.current_sampling_weights,
                seed=schedule_seed,
            )
            expanded_schedule = np.repeat(np.asarray(self.batch_dataset_indices, dtype=np.int64), self.batch_size)
            self.sample_dataset_indices = expanded_schedule.tolist()
            self.sample_counts = (np.asarray(batch_counts, dtype=np.int64) * self.batch_size).tolist()
        else:
            self.sample_dataset_indices, self.sample_counts = self._build_sample_indices(
                n_iter=self.n_iter,
                weights=self.current_sampling_weights,
                seed=schedule_seed,
            )
            self.batch_dataset_indices = None

    def __len__(self):
        if self.training:
            return self.n_iter
        return int(sum(len(ds) for ds in self.datasets))

    def __getitem__(self, idx):
        if self.training:
            dataset_idx = self.sample_dataset_indices[int(idx) % self.n_iter]
            # Child datasets already randomize image sampling in training mode.
            return self.datasets[dataset_idx][0]

        idx = int(idx)
        if idx < 0:
            idx = len(self) + idx
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        start = 0
        for dataset_idx, end in enumerate(self.cumulative_lengths):
            if idx < end:
                return self.datasets[dataset_idx][idx - start]
            start = end

        raise IndexError(idx)

    def sampling_summary(self):
        ratios = []
        counts = self.sample_counts or [0] * len(self.datasets)
        for name, weight, count, image_count in zip(
            self.dataset_names,
            self.current_sampling_weights,
            counts,
            self.dataset_image_counts,
        ):
            ratios.append(
                {
                    "name": name,
                    "probability": float(weight),
                    "count_per_epoch": int(count) * self.report_count_scale,
                    "image_count": int(image_count),
                    "epoch": int(self.current_epoch),
                }
            )
        return ratios

    def __repr__(self):
        components = ", ".join(
            [
                f"{name}(p={weight:.3f}, images={image_count})"
                for name, weight, image_count in zip(
                    self.dataset_names,
                    self.current_sampling_weights,
                    self.dataset_image_counts,
                )
            ]
        )
        if self.training:
            return f"MixedDataset(training=True, n_iter={self.n_iter}, {components})"
        return f"MixedDataset(training=False, {components})"
