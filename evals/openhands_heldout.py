"""Run OpenHands' own Multi-SWE-bench or SWE-bench Pro inference on heldout_ml_v1 (2026-11-20).

  openhands_heldout.py msb <multiswebench-infer arguments>    (needs CS769_MSB_RAW: the raw Multi-SWE-bench rows)
  openhands_heldout.py pro <swebenchpro-infer arguments>

Run with OpenHands' own Python (<openhands repo>/.venv/bin/python) from its repo directory. Everything is stock except one
environment fix for Multi-SWE-bench: the pinned adapter starts every task from the repo-level `mswebench/<org>_m_<repo>:base`
image and copies that repo without checking out the task's base commit, so the agent would see the wrong code. Multi-SWE-bench
publishes a per-task image, `mswebench/<org>_m_<repo>:pr-<number>`, with the repo at the task's base commit (its own grader uses
it), and this wrapper points the adapter at that. The prompt, tools, agent and limits are unchanged.
"""
import json
import os
import sys


def msb_pr_images():
    images = {}
    for line in open(os.environ['CS769_MSB_RAW']):
        row = json.loads(line)
        images[row['instance_id']] = f"mswebench/{row['org']}_m_{row['repo']}:pr-{row['number']}".lower()
    return images


def short_sdk_sha():
    """Build tags start with the SDK commit; with the full 40-character ID, SWE-bench Pro's long task names push tags past
    Docker's 128-character limit. Use the 7-character ID (as IMAGE_TAG_PREFIX already does). Only image names change."""
    from benchmarks.utils import build_utils
    original = build_utils._get_sdk_submodule_info

    def short():
        ref, sha, version = original()
        return ref, sha[:7], version
    build_utils._get_sdk_submodule_info = short


def main():
    which, sys.argv = sys.argv[1], [sys.argv[0], *sys.argv[2:]]
    short_sdk_sha()
    if which == 'msb':
        from benchmarks.multiswebench import run_infer
        images = msb_pr_images()
        run_infer.get_official_docker_image = lambda instance, docker_image_prefix=None: images[instance['instance_id']]
        run_infer.main()
    elif which == 'pro':
        from benchmarks.swebenchpro import run_infer
        run_infer.main()
    else:
        raise SystemExit(f'unknown dataset {which}')


if __name__ == '__main__':
    main()
