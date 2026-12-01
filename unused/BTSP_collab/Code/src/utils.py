import torch


def chance_corrected_cosine(cosine, chance):
    """Chance is 0, perfect recall is 1; keep negative scores below chance."""
    if not 0 <= chance < 1:
        raise ValueError('Need 0 <= chance < 1')
    return (cosine-chance)/(1-chance)


def recency_weighted_recall(scores, alpha=.8):
    """Rows are memories, columns are checkpoints; weight current recall by age."""
    if not 0 <= alpha <= 1:
        raise ValueError('Need 0 <= alpha <= 1')
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not len(scores):
        raise ValueError('Need a nonempty square pattern/checkpoint matrix')
    means = []
    for j in range(len(scores)):
        age = torch.arange(j, -1, -1, device=scores.device, dtype=torch.float64)
        w = alpha**age
        means.append((w*scores[:j+1,j]).sum()/w.sum())
    return torch.stack(means)


def sparsemoid(x, k, beta):
    """Smooth top-K; last axis is neurons."""
    if not 1 <= k < x.shape[-1]:
        raise ValueError('Need 1 <= k < number of neurons')
    ordered = x.sort(dim=-1, descending=True).values
    threshold = ordered[..., k-1:k+1].mean(-1, keepdim=True)
    return torch.sigmoid(beta * (x - threshold))


def binary_topk(x, k):
    """Exactly K ones; ties go to the lowest neuron indices."""
    if not 1 <= k <= x.shape[-1]:
        raise ValueError('Need 1 <= K <= number of neurons')
    indices = x.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return torch.zeros_like(x).scatter_(-1, indices, 1.)


def random_patterns(n, size, k, generator=None):
    """Binary patterns with exactly k active entries."""
    if not 0 <= k <= size:
        raise ValueError('Need 0 <= k <= size')
    indices = torch.rand(n, size, generator=generator).argsort(-1)[:, :k]
    return torch.zeros(n, size).scatter_(1, indices, 1.)


def independent_inputs(track, n=1000, seed=37):
    """Independent place-field samples and sensory patterns, without temporal swaps."""
    if n < 1 or track.spatial_k is None:
        raise ValueError('Need n >= 1 and a fixed spatial_k')
    g = torch.Generator().manual_seed(seed)
    position = torch.randint(track.length, (n,), generator=g)
    indices = torch.multinomial(track.p_space[position], track.spatial_k,
                                replacement=False, generator=g)
    space = torch.zeros(n, track.n_space).scatter_(1, indices, 1.)
    sensory = random_patterns(n, track.n_sensory, track.sensory_k, g)
    return torch.cat([space, sensory], -1), position


def sparse_topk(x, k, beta):
    """Exactly K nonzero, bounded activities; gradients through selected values."""
    values = sparsemoid(x, k, beta)
    indices = x.topk(k, dim=-1).indices
    return torch.zeros_like(x).scatter(-1, indices, values.gather(-1, indices))


def swap_pattern(x, N_swaps, generator=None):
    """Swap active/inactive entries, both selected from the original pattern."""
    on = torch.where(x == 1)[0]
    off = torch.where(x == 0)[0]
    if not 0 <= N_swaps <= min(len(on), len(off)):
        raise ValueError('Too many swaps for this pattern')
    y = x.clone()
    y[on[torch.randperm(len(on), generator=generator)[:N_swaps]]] = 0
    y[off[torch.randperm(len(off), generator=generator)[:N_swaps]]] = 1
    return y


def compete(x, landmark, k, generator=None):
    """Random top-K among cells active in either pattern (equal priority)."""
    candidates = (x > 0) | (landmark > 0)
    if candidates.sum() < k:
        raise ValueError('Fewer than k candidates')
    scores = torch.rand(x.shape, generator=generator)
    scores[~candidates] = -1
    y = torch.zeros_like(x)
    y[scores.topk(k).indices] = 1
    return y


def make_track(n_laps=4, n_positions=100, n_space=50, n_sensory=50,
               field_width=5., cue_positions=(25, 75), cue_width=10,
               sensory_k=10, seed=1, sensory_patterns=None):
    """Circular laps. Rows are time, columns are neurons; widths are in bins."""
    if min(n_laps, n_positions, n_space, n_sensory) < 1 or field_width <= 0:
        raise ValueError('Sizes and field_width must be positive')
    if not 0 < cue_width <= n_positions or not len(cue_positions):
        raise ValueError('Need cue positions and 0 < cue_width <= n_positions')
    g = torch.Generator().manual_seed(seed)
    position = torch.arange(n_positions).float()
    centres = torch.arange(n_space) * n_positions / n_space
    distance = (position[:, None] - centres).abs()
    distance = torch.minimum(distance, n_positions - distance)
    p_space = torch.exp(-0.5 * (distance / field_width)**2)
    space = (torch.rand(n_laps, n_positions, n_space, generator=g)
             < p_space).float()

    if sensory_patterns is None:
        sensory_patterns = random_patterns(len(cue_positions), n_sensory, sensory_k, g)
    sensory_patterns = torch.as_tensor(sensory_patterns, dtype=torch.float32).clone()
    if sensory_patterns.shape != (len(cue_positions), n_sensory):
        raise ValueError('One sensory pattern per cue position is required')
    if not ((sensory_patterns == 0) | (sensory_patterns == 1)).all():
        raise ValueError('Sensory patterns must be binary')

    cue_id = torch.full((n_positions,), -1, dtype=torch.long)
    sensory = torch.zeros(n_positions, n_sensory)
    for cue, centre in enumerate(cue_positions):
        # Half-open windows keep the requested integer width, including wraparound.
        delta = (position - centre + n_positions / 2) % n_positions - n_positions / 2
        mask = (delta >= -cue_width / 2) & (delta < cue_width / 2)
        if (cue_id[mask] != -1).any():
            raise ValueError('Cue windows overlap; move cues or reduce cue_width')
        sensory[mask] = sensory_patterns[cue]
        cue_id[mask] = cue
    sensory = sensory[None].repeat(n_laps, 1, 1)
    return dict(X=torch.cat([space, sensory], -1), space=space, sensory=sensory,
                p_space=p_space, sensory_patterns=sensory_patterns,
                position=position, cue_id=cue_id, field_centres=centres)
