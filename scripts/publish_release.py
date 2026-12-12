"""Publish a reviewed Ferrence version from the validated master commit."""

import argparse
import json
import os
import re
import subprocess

from prepare_release import ROOT, prepare, version_key


WORKFLOWS = {
    "native-builds.yml": {
        f"Build and link {backend}"
        for backend in ("cuda", "hybrid", "hip", "hip-hybrid", "tp2-cuda", "tp2-hip")
    },
    "dashboard.yml": {"verify"},
}


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]))


def require_green(sha):
    # Manual runs and pull request builds cannot substitute for the master push.
    for workflow, required in WORKFLOWS.items():
        query = f"branch=master&event=push&head_sha={sha}&per_page=1"
        runs = api(f"actions/workflows/{workflow}/runs?{query}")["workflow_runs"]
        if not runs or runs[0]["head_sha"] != sha or runs[0]["conclusion"] != "success":
            raise ValueError(f"{workflow} needs a successful master push run for {sha}")
        jobs = api(f"actions/runs/{runs[0]['id']}/jobs?filter=latest&per_page=100")["jobs"]
        passed = {job["name"] for job in jobs if job["conclusion"] == "success"}
        if required - passed:
            raise ValueError(f"Missing successful jobs in {workflow}: {sorted(required - passed)}")


def publish(version, sha, dry_run):
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or sha != os.environ.get("GITHUB_SHA"):
        raise ValueError("The approved commit must match the full workflow SHA")
    if os.environ.get("GITHUB_REF") != "refs/heads/master":
        raise ValueError("Select the master branch")
    prepare(version, check=True)
    tag = f"v{version}"
    previous = api("releases/latest")["tag_name"]
    if not previous.startswith("v") or version_key(version) <= version_key(previous[1:]):
        raise ValueError(f"{tag} must be newer than {previous}")
    notes = (ROOT / "docs" / "releases" / f"{tag}.md").read_text(encoding="utf-8").strip()
    if not notes:
        raise ValueError("Release notes are empty")
    require_green(sha)
    refs = api(f"git/matching-refs/tags/{tag}")
    if any(ref["ref"] == f"refs/tags/{tag}" for ref in refs):
        raise ValueError(f"Refusing to reuse an existing tag {tag}")
    if api("git/ref/heads/master")["object"]["sha"] != sha:
        raise ValueError("master moved since approval")
    if dry_run:
        print(f"Validated {tag} at {sha}. No release created.")
        return

    subprocess.run([
        "gh", "release", "create", tag, "--repo", os.environ["GITHUB_REPOSITORY"],
        "--target", sha, "--title", f"Ferrence {tag}", "--notes", notes,
        "--generate-notes", "--notes-start-tag", previous,
    ], check=True)

    release = api(f"releases/tags/{tag}")
    target = api(f"git/ref/tags/{tag}")["object"]
    if (release["draft"] or release["prerelease"] or release["tag_name"] != tag
            or target["type"] != "commit" or target["sha"] != sha):
        raise ValueError("Check publication and tag target before notifying users")
    print(release["html_url"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("commit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        publish(args.version, args.commit, args.dry_run)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
