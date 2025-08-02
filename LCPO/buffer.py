import random

class ReservoirBuffer:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size  # 最大缓冲区大小
        self.buffer = []              # 存储样本，每个样本为字典：{'text': ..., 'embedding': ...}
        self.total_seen = 0           # 累计添加样本数量

    def add(self, sample):
        """
        sample: 字典，格式为 {'text': str, 'embedding': numpy.ndarray}
        """
        self.total_seen += 1
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(sample)
        else:
            s = random.randint(0, self.total_seen - 1)
            if s < self.buffer_size:
                self.buffer[s] = sample

    def get_all(self):
        return self.buffer

