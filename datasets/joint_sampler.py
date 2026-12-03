"""Task-grouped batch sampler for joint multi-task training (stage 1).

Samples of different datasets carry different fields (an object prompt only for dense captioning) and text lengths,
so every batch is drawn from a single sub-dataset of the ConcatDataset.  Batches are shuffled within each task, the
batch order is shuffled across tasks (tasks interleave) and the batches are sharded across DDP ranks.
"""
import torch


class TaskGroupedBatchSampler(torch.utils.data.Sampler):
    def __init__(self, concat_dataset, batch_size, num_replicas=1, rank=0,
                 shuffle=True, drop_last=True):
        cum = [0] + list(concat_dataset.cumulative_sizes)
        self.ranges = [(cum[i], cum[i + 1]) for i in range(len(cum) - 1)]
        self.batch_size = int(batch_size)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._len = len(self._build(0))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _build(self, epoch):
        g = torch.Generator()
        g.manual_seed(0xF00D + epoch)
        batches = []
        for lo, hi in self.ranges:
            idxs = list(range(lo, hi))
            if self.shuffle:
                idxs = [idxs[i] for i in torch.randperm(len(idxs), generator=g).tolist()]
            end = len(idxs) - (len(idxs) % self.batch_size) if self.drop_last else len(idxs)
            for i in range(0, end, self.batch_size):
                b = idxs[i:i + self.batch_size]
                if b:
                    batches.append(b)
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches), generator=g).tolist()]
        # even split across ranks: drop to a multiple of num_replicas, then stride
        nb = (len(batches) // self.num_replicas) * self.num_replicas
        return batches[:nb][self.rank::self.num_replicas]

    def __iter__(self):
        yield from self._build(self.epoch)

    def __len__(self):
        return self._len
