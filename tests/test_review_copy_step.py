"""Runs the real "Keep a review copy" step of produce.yml under bash -e with a fake gh and sleep.

Nothing here calls GitHub."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from tests.test_variation_history import WORKFLOW, _bash, _posix_path

STEP = "Keep a review copy as a draft release"

# The fake gh logs every call. CREATE_FAILS: "<tag> <how many creates of it fail>" lines.
# IS_DRAFT is what `release view` prints; empty means there is no such release.
# A create also fails if it is not a draft or an asset file does not exist.
FAKE_GH = r'''#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
case "$2" in
  create)
    case " $* " in *" --draft "*) ;; *) echo "not a draft"; exit 1;; esac
    test -f "${@: -1}" && test -f "${@: -2:1}" || { echo "missing asset"; exit 1; }
    fails=$(printf '%s\n' "$CREATE_FAILS" | awk -v t="$3" '$1 == t {print $2}')
    n=$(grep -c "^release create $3 " "$FAKE_DIR/calls")
    [ "$n" -gt "${fails:-0}" ] || exit 1
    ;;
  view) [ -n "$IS_DRAFT" ] || exit 1; echo "$IS_DRAFT" ;;
esac
'''


def _workflow_step():
    with WORKFLOW.open("r", encoding="utf-8") as f:
        steps = yaml.safe_load(f)["jobs"]["produce"]["steps"]
    return {s.get("name"): s for s in steps}


class TestReviewCopyStep(unittest.TestCase):

    def _run(self, files, create_fails="", is_draft="true"):
        if _bash() is None:
            self.skipTest("no usable bash (Git Bash on Windows) found")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "bin"
            fake.mkdir()
            (fake / "gh").write_text(FAKE_GH, encoding="utf-8", newline="\n")
            (fake / "sleep").write_text("#!/bin/bash\nexit 0\n", newline="\n")
            copies = root / "review copies"
            copies.mkdir()
            for name in files:
                (copies / name).write_bytes(b"{}")
            script = root / "step.sh"
            script.write_text(
                f'export PATH="{_posix_path(fake)}:$PATH"\nchmod +x "{_posix_path(fake)}"/*\n'
                + _workflow_step()[STEP]["run"], encoding="utf-8", newline="\n")
            env = dict(os.environ, FAKE_DIR=_posix_path(fake), CREATE_FAILS=create_fails,
                       IS_DRAFT=is_draft, REVIEW_COPY_DIR=_posix_path(copies))
            result = subprocess.run([_bash(), "-e", _posix_path(script)],
                                    capture_output=True, text=True, timeout=120, env=env)
            log = fake / "calls"
            calls = log.read_text().splitlines() if log.exists() else []
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return result.stdout, calls, _posix_path(copies)

    def test_step_settings(self):
        steps = _workflow_step()
        step = steps[STEP]
        self.assertEqual(step["if"], "always()")
        self.assertIs(step["continue-on-error"], True)
        self.assertEqual(step["env"]["GH_TOKEN"], "${{ github.token }}")
        self.assertEqual(step["env"]["REVIEW_COPY_DIR"], "${{ runner.temp }}/review-copies")
        self.assertEqual(steps["Run queue orchestrator"]["env"]["REVIEW_COPY_DIR"],
                         step["env"]["REVIEW_COPY_DIR"])
        self.assertNotIn("${{", step["run"])

    def test_success_uploads_only_the_pair(self):
        out, calls, folder = self._run(["abc.mp4", "abc.json", "secret.txt"])
        self.assertEqual(len(calls), 1, calls)
        self.assertTrue(calls[0].startswith("release create review-abc --draft --title "), calls[0])
        self.assertTrue(calls[0].endswith(f"{folder}/abc.mp4 {folder}/abc.json"), calls[0])
        self.assertNotIn("secret", calls[0])
        self.assertNotIn("::warning::", out)

    def test_id_starting_with_a_dash(self):
        out, calls, folder = self._run(["-x_1.mp4", "-x_1.json"])
        self.assertTrue(calls[0].startswith("release create review--x_1 --draft "), calls[0])
        self.assertTrue(calls[0].endswith(f"{folder}/-x_1.mp4 {folder}/-x_1.json"), calls[0])

    def test_first_try_fails_then_draft_is_deleted_and_retried(self):
        out, calls, _ = self._run(["abc.mp4", "abc.json"], create_fails="review-abc 1")
        self.assertEqual([c.split()[1] for c in calls], ["create", "view", "delete", "create"])
        self.assertEqual(calls[2], "release delete review-abc --yes")
        self.assertNotIn("::warning::", out)

    def test_nothing_to_delete_before_retry(self):
        for is_draft in ("", "false"):  # no release, or a published one
            _, calls, _ = self._run(["abc.mp4", "abc.json"], "review-abc 1", is_draft)
            self.assertEqual([c.split()[1] for c in calls], ["create", "view", "create"])

    def test_all_tries_fail_and_others_still_saved(self):
        out, calls, _ = self._run(["a.mp4", "a.json", "b.mp4", "b.json"],
                                  create_fails="review-a 9")
        creates = [c.split()[2] for c in calls if c.startswith("release create")]
        self.assertEqual(creates, ["review-a"] * 3 + ["review-b"])
        warnings = [l for l in out.splitlines() if l.startswith("::warning::")]
        self.assertEqual(len(warnings), 1, out)
        self.assertTrue(warnings[0].endswith(": a"), warnings[0])

    def test_no_files_or_incomplete_pair(self):
        for files in ([], ["abc.json"], ["abc.mp4"]):
            out, calls, _ = self._run(files)
            self.assertEqual(calls, [])
            self.assertNotIn("::warning::", out)
