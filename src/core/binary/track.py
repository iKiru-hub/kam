import torch

from .utils import random_patterns, swap_pattern, compete


class Track:
    def __init__(self, length=200, n_sensory=50, sensory_k=10, N_swaps=1,
                 landmarks=(), landmark_width=5, circular=False, seed=1,
                 n_space=50, field_width=5., R_base=.1, R_landmark=1.,
                 landmark_mode='independent', spatial_k=None, reverse_second_half=False):
        """One forward sensory lap, reset and repeated on each circuit."""
        if length < 2:
            raise ValueError('Need length >= 2')
        if reverse_second_half and (not circular or length % 2):
            raise ValueError('Legacy reversal needs circular=True and an even length')
        if not 1 <= sensory_k < n_sensory:
            raise ValueError('Need 1 <= sensory_k < n_sensory')
        if not 0 <= N_swaps <= min(sensory_k, n_sensory - sensory_k):
            raise ValueError('N_swaps exceeds the available active/inactive cells')
        if n_space < 1 or field_width <= 0:
            raise ValueError('Need n_space >= 1 and field_width > 0')
        if spatial_k is not None and not 1 <= spatial_k <= n_space:
            raise ValueError('spatial_k must be between 1 and n_space')
        salience = torch.tensor([R_base, R_landmark], dtype=torch.float32)
        if not (torch.isfinite(salience) & (salience >= 0)).all():
            raise ValueError('Salience must be finite and nonnegative')
        self.R_base, self.R_landmark = float(R_base), float(R_landmark)
        if landmark_mode not in ('independent', 'constant', 'competition'):
            raise ValueError('landmark_mode must be independent, constant or competition')
        self.landmark_mode = landmark_mode
        self.length, self.circular, self.seed = length, circular, seed
        self.reverse_second_half = reverse_second_half
        self.n_sensory, self.sensory_k = n_sensory, sensory_k
        self.N_swaps, self.n_space = N_swaps, n_space
        self.field_width = field_width
        self.spatial_k = spatial_k
        self.position = torch.arange(length).float()
        steps = length // 2 if reverse_second_half else length
        g = torch.Generator().manual_seed(seed)

        # Supply positions, or dicts with position and width for individual widths.
        self.landmarks = []
        self.landmark_id = torch.full((steps,), -1, dtype=torch.long)
        for i, item in enumerate(landmarks):
            item = dict(item) if isinstance(item, dict) else {'position': item}
            position, width = item['position'], item.get('width', landmark_width)
            if not isinstance(position, int) or not isinstance(width, int) or width < 1:
                raise ValueError('Landmark position and width must be integers; width > 0')
            start = position - width // 2
            stop = start + width
            if start < 0 or stop > steps:
                raise ValueError('Landmark window must fit in the generated trajectory')
            if (self.landmark_id[start:stop] >= 0).any():
                raise ValueError('Landmark windows overlap')
            pattern = random_patterns(1, n_sensory, sensory_k, g)[0]
            self.landmarks.append(dict(position=position, width=width, pattern=pattern))
            self.landmark_id[start:stop] = i

        # Keep the background independent of landmark patterns, positions and widths.
        background_g = (torch.Generator().manual_seed(seed + 1_000_000)
                        if landmark_mode == 'independent' else g)
        previous = random_patterns(1, n_sensory, sensory_k, background_g)[0]
        sensory, proposals = [], []
        for t in range(steps):
            landmark = self.landmark_id[t].item()
            if landmark_mode == 'independent':
                proposal = swap_pattern(previous, N_swaps, background_g) if t else previous.clone()
                previous = proposal
                pattern = self.landmarks[landmark]['pattern'] if landmark >= 0 else proposal
            elif landmark >= 0 and landmark_mode == 'constant':
                # Legacy behavior: the landmark becomes the next walk's starting point.
                previous = self.landmarks[landmark]['pattern'].clone()
                proposal = previous.clone()
                pattern = previous
            else:
                proposal = swap_pattern(previous, N_swaps, g) if t else previous.clone()
                previous = (compete(proposal, self.landmarks[landmark]['pattern'], sensory_k, g)
                            if landmark >= 0 else proposal)
                pattern = previous
            proposals.append(proposal.clone())
            sensory.append(pattern.clone())
        self.sensory = torch.stack(sensory)
        self.proposals = torch.stack(proposals)
        if reverse_second_half:  # Reproduce the earlier out-and-back experiments.
            self.sensory = torch.cat([self.sensory, self.sensory.flip(0)])
            self.proposals = torch.cat([self.proposals, self.proposals.flip(0)])
            self.landmark_id = torch.cat([self.landmark_id, self.landmark_id.flip(0)])
        self.background = self.proposals if landmark_mode == 'independent' else None

        self.R = torch.where(self.landmark_id >= 0, self.R_landmark, self.R_base)

        self.field_centres = torch.arange(n_space) * length / n_space
        distance = (self.position[:, None] - self.field_centres).abs()
        if circular:
            distance = torch.minimum(distance, length - distance)
        self.p_space = torch.exp(-0.5 * (distance / field_width)**2)

    def sample(self, n_laps=1, seed=None):
        """Replay the sensory lap from its first pattern; fresh spatial firing."""
        if n_laps < 1:
            raise ValueError('Need at least one lap')
        g = torch.Generator().manual_seed(self.seed + 1 if seed is None else seed)
        if self.spatial_k is None:  # Historical Bernoulli place-field sampling.
            space = (torch.rand(n_laps, self.length, self.n_space, generator=g)
                     < self.p_space).float()
        else:
            indices = torch.multinomial(self.p_space.repeat(n_laps,1), self.spatial_k,
                                        replacement=False, generator=g)
            space = torch.zeros(n_laps*self.length,self.n_space).scatter_(1,indices,1.)
            space = space.reshape(n_laps,self.length,self.n_space)
        sensory = self.sensory[None].repeat(n_laps, 1, 1)
        return dict(X=torch.cat([space, sensory], -1), space=space, sensory=sensory,
                    R=self.R[None].repeat(n_laps, 1))
