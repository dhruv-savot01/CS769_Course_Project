"""Write the SWE-Gym task lists: the RL pool and the validation selection set. Fails if a list breaks the data boundary."""
import json
import random
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter

OUT = Path(__file__).resolve().parents[1] / 'configs' / 'tasks'
rows = load_dataset('SWE-Gym/SWE-Gym', split='train')
test = RepoFilter('exclusions.json')
validation = RepoFilter('validation_repos.json')
test.check(r['repo'] for r in rows)
pool = sorted(r['instance_id'] for r in rows if not validation.blocked(r['repo']))
held = sorted((r['instance_id'], r['repo']) for r in rows if validation.blocked(r['repo']))
RepoFilter('exclusions.json', 'validation_repos.json').check(i.rsplit('-', 1)[0] for i in pool)
rng = random.Random(769)
screen = rng.sample(pool, 600)
OUT.mkdir(exist_ok=True)
(OUT / 'swe_gym_rl_pool.txt').write_text('\n'.join(pool) + '\n')
(OUT / 'swe_gym_screen_v1.txt').write_text('\n'.join(sorted(screen)) + '\n')
by_repo = {}
for iid, repo in held:
    by_repo.setdefault(repo, []).append(iid)
# Each repo contributes in proportion to its size, with a floor, so one repo can't decide validation.
selection = []
for repo, ids in sorted(by_repo.items()):
    selection += rng.sample(sorted(ids), max(8, round(100 * len(ids) / len(held))))
(OUT / 'swe_gym_selection_v1.txt').write_text('\n'.join(sorted(selection)) + '\n')
print(len(pool), len(screen), len(held), len(selection), {k: len(v) for k, v in by_repo.items()})
