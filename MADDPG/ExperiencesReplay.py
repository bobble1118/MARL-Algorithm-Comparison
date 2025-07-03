import numpy as np

class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)        # 儲存優先值
        self.data = np.zeros(capacity, dtype=object)  # 儲存 transition
        self.data_pointer = 0
        self.size = 0

    def add(self, priority, data):
        tree_index = self.data_pointer + self.capacity - 1
        self.data[self.data_pointer] = data
        self.update(tree_index, priority)

        self.data_pointer += 1
        if self.size < self.capacity:
            self.size += 1
        if self.data_pointer >= self.capacity:  # 循環覆蓋
            self.data_pointer = 0

    def update(self, tree_index, priority):
        change = priority - self.tree[tree_index]
        self.tree[tree_index] = priority

        # propagate to root
        while tree_index != 0:
            tree_index = (tree_index - 1) // 2  # parent index
            self.tree[tree_index] += change

    def get_leaf(self, v):
        parent = 0
        while True:
            left = 2 * parent + 1
            right = left + 1
            if left >= len(self.tree):
                leaf_index = parent
                break
            else:
                if v <= self.tree[left]:
                    parent = left
                else:
                    v -= self.tree[left]
                    parent = right
        data_index = leaf_index - self.capacity + 1
        return leaf_index, self.tree[leaf_index], self.data[data_index]
    
    def __len__(self):
        return self.size

    @property
    def total_priority(self):
        return self.tree[0]  # root 節點

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment=0.001):
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = 1e-5
        self.tree = SumTree(capacity)
        self.capacity = capacity
        

    def push(self, state, action, reward, next_state, done, fail, td_error=None):
        priority = (abs(td_error) + self.epsilon) ** self.alpha if td_error is not None else 1.0
        transition = (state, action, reward, next_state, done, fail)
        self.tree.add(priority, transition)

    def sample(self, batch_size, return_indices=False):
        batch = []
        indices = []
        priorities = []
        segment = self.tree.total_priority / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            v = np.random.uniform(a, b)
            index, priority, data = self.tree.get_leaf(v)
            batch.append(data)
            indices.append(index)
            priorities.append(priority)

        sampling_probabilities = np.array(priorities) / self.tree.total_priority
        weights = (self.capacity * sampling_probabilities) ** (-self.beta)
        weights /= weights.max()
        self.beta = min(1.0, self.beta + self.beta_increment)

        states, actions, rewards, next_states, dones, fails = map(np.array, zip(*batch))
        if return_indices:
            return states, actions, rewards, next_states, dones, fails, weights, indices
        else:
            return states, actions, rewards, next_states, dones, fails, weights

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)

    def __len__(self):
        return len(self.tree)

    def clear(self):
        self.tree = SumTree(self.capacity)
