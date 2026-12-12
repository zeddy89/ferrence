"""Exercise the publication gate without writing to GitHub."""

import unittest
from unittest.mock import patch

import publish_release as release


SHA = "a" * 40


class PublishTests(unittest.TestCase):
    def setUp(self):
        def mock(target, **kwargs):
            obj = patch(target, **kwargs)
            self.addCleanup(obj.stop)
            return obj.start()

        env = patch.dict("os.environ", GITHUB_REPOSITORY="owner/repo", GITHUB_SHA=SHA,
                         GITHUB_REF="refs/heads/master")
        env.start()
        self.addCleanup(env.stop)
        mock("publish_release.prepare")
        mock("pathlib.Path.read_text", return_value="Fix prefill drift")
        self.write = mock("publish_release.subprocess.run")
        self.api = mock("publish_release.api", side_effect=self.response)
        self.branch = SHA
        self.refs = []
        self.check = "success"
        self.ignore = None
        self.tag_sha = SHA

    def response(self, path):
        if path == "git/ref/heads/master":
            return {"object": {"sha": self.branch}}
        if path == "releases/latest":
            return {"tag_name": "v0.2.0"}
        if path.startswith("actions/workflows/"):
            self.assertIn(f"branch=master&event=push&head_sha={SHA}", path)
            return {"workflow_runs": [{"id": path.split("/")[2], "head_sha": SHA,
                                      "conclusion": self.check}]}
        if path.startswith("actions/runs/"):
            return {"jobs": [{"name": name, "conclusion": "success"}
                             for name in release.WORKFLOWS[path.split("/")[2]]
                             if name != self.ignore]}
        if path == "git/matching-refs/tags/v0.2.1":
            return self.refs
        if path == "git/ref/tags/v0.2.1":
            return {"object": {"type": "commit", "sha": self.tag_sha}}
        if path == "releases/tags/v0.2.1":
            return {"draft": False, "prerelease": False, "tag_name": "v0.2.1",
                    "html_url": "https://example.org/v0.2.1"}
        self.fail(f"Unexpected request {path}")

    def test_publish_only_approved_commit(self):
        release.publish("0.2.1", SHA, dry_run=True)
        self.write.assert_not_called()
        release.publish("0.2.1", SHA, dry_run=False)
        self.write.assert_called_once()
        command = self.write.call_args.args[0]
        self.assertEqual(command[:4], ["gh", "release", "create", "v0.2.1"])
        self.assertEqual(command[command.index("--target") + 1], SHA)
        self.assertIn("--generate-notes", command)

    def test_block_before_writing(self):
        for key, value in [("branch", "b" * 40), ("check", None), ("check", "failure"),
                           ("ignore", "Build and link cuda"), ("ignore", "verify"),
                           ("refs", [{"ref": "refs/tags/v0.2.1"}])]:
            with self.subTest(key=key, value=value), patch.object(self, key, value):
                with self.assertRaises(ValueError):
                    release.publish("0.2.1", SHA, dry_run=False)
        for version, commit in [("0.2.0", SHA), ("0.2.1", "b" * 40)]:
            with self.assertRaises(ValueError):
                release.publish(version, commit, dry_run=False)
        self.write.assert_not_called()

    def test_verify_published_tag(self):
        self.tag_sha = "b" * 40
        with self.assertRaisesRegex(ValueError, "Check publication"):
            release.publish("0.2.1", SHA, dry_run=False)


if __name__ == "__main__":
    unittest.main()
