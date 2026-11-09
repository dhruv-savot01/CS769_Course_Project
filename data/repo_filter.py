"""The training data boundary. Every source goes through this, and a build fails if a blocked repo gets past it.

Repos are compared by normalized owner/name and also by bare name, which catches forks and renames
(PHP-CS-Fixer has moved owners, for example). That also blocks some unrelated repos that share a name,
and losing those is cheap.
"""
import json
import re
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def normalize(repo):
    """owner/name, owner__name, pallets_1776_flask, pandas-dev_s_pandas and swesmith/owner__name.abc123 become (owner, name)."""
    text = repo.strip().lower()
    if text.startswith('swesmith/'):
        text = re.sub(r'\.[0-9a-f]{8}$', '', text[len('swesmith/'):])
    for sep in ('/', '__', '_1776_', '_s_'):
        if sep in text:
            owner, name = text.split(sep, 1)
            return owner, name
    return '', text


class RepoFilter:
    def __init__(self, *lists):
        self.pairs, self.names = set(), set()
        for path in lists:
            for repo in json.loads(Path(CONFIGS, path).read_text())['repos']:
                owner, name = normalize(repo)
                self.pairs.add((owner, name))
                self.names.add(name)

    def blocked(self, repo):
        owner, name = normalize(repo)
        return (owner, name) in self.pairs or name in self.names

    def check(self, repos):
        """Call on the finished build's repos."""
        bad = sorted({r for r in repos if self.blocked(r)})
        if bad:
            raise SystemExit(f'BUILD FAILED, blocked repos in the output: {bad}')
