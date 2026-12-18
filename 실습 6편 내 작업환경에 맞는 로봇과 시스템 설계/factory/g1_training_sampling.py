"""Pure helpers for audited correction replay and frozen feature reuse."""
import hashlib
import json


def feature_key(sample):
    # Paths, episode names and sampling priorities do not affect model inputs.
    # RGB contents, state AND target actions do; the cache stores all three.
    return hashlib.sha256(json.dumps({k: sample[k] for k in
        ('image_sha256', 'state', 'actions')}, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def compatible_cache(previous, current, previous_config, current_config,
                     previous_processor, current_processor):
    for key in ('input_transform',):
        if previous[key] != current[key]:
            raise ValueError('Feature cache contract mismatch: ' + key)
    if (previous['frozen_parameter_hashes_before']['backbone'] !=
            current['frozen_parameter_hashes_before']['backbone']):
        raise ValueError('Frozen visual backbone mismatch')
    old = {k: v for k, v in previous_config.items() if k != 'model_path'}
    new = {k: v for k, v in current_config.items() if k != 'model_path'}
    if old != new or previous_processor != current_processor:
        raise ValueError('Preprocessing or normalization contract changed')
    if not previous_processor:
        raise ValueError('Missing processor contracts')


def select_episode(rng, episodes, priority_prefixes=(), priority_probability=0.):
    if not 0 <= priority_probability <= 1:
        raise ValueError('Invalid priority probability')
    priority = [ep for ep in episodes if any(ep.startswith(p) for p in priority_prefixes)]
    ordinary = [ep for ep in episodes if ep not in priority]
    if not priority:
        return rng.choice(episodes), False
    if not ordinary:
        return rng.choice(priority), True
    use_priority = rng.random() < priority_probability
    return rng.choice(priority if use_priority else ordinary), use_priority


def select_source_balanced_episode(rng, episodes, episode_groups):
    """Replayed copies of one source must not gain probability through copy count."""
    groups={}
    for episode in episodes:
        group=episode_groups[episode]
        if not group:raise ValueError('Source balancing requires declared provenance')
        groups.setdefault(group,[]).append(episode)
    if not groups:raise ValueError('No episodes to sample')
    return rng.choice(groups[rng.choice(sorted(groups))])


def select_mixed_source_episode(rng, episodes, episode_groups, priority_prefixes, probability):
    """Control correction replay share before balancing independent sources."""
    if not 0 <= probability <= 1:
        raise ValueError('Invalid correction replay probability')
    corrected = [ep for ep in episodes if any(ep.startswith(p) for p in priority_prefixes)]
    retained = [ep for ep in episodes if ep not in corrected]
    if not corrected or not retained:
        raise ValueError('Each variant needs both retained and corrective demonstrations')
    pool = corrected if rng.random() < probability else retained
    return select_source_balanced_episode(rng, pool, episode_groups)


def warmup_factor(step, warmup_steps):
    if step < 1 or warmup_steps < 0:
        raise ValueError('Invalid warmup step')
    return min(1., step / warmup_steps) if warmup_steps else 1.
