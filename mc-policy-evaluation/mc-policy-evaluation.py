import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    """
    Returns the state values as a NumPy array.
    """
    # Write code here
    sums = np.zeros(n_states, dtype=float)
    counts = np.zeros(n_states, dtype=float)
    for episode in episodes:
        episode = np.asarray(episode, dtype=float)
        if episode.size == 0:
            continue
        # episode: (N, 2)
        states = episode[:, 0].astype(int)  # (N,)
        rewards = episode[:, 1]             # (N,)
        horizon = rewards.shape[0]
        returns = np.zeros(horizon, dtype=float)
        running = 0.0
        for t in range(horizon - 1, -1, -1):
            running = rewards[t] + gamma * running
            returns[t] = running
        unique_states, first_idx = np.unique(states, return_index=True)
        sums[unique_states] += returns[first_idx]
        counts[unique_states] += 1
    values = np.zeros(n_states, dtype=float)
    visited = counts > 0
    values[visited] = sums[visited] / counts[visited]
    return values