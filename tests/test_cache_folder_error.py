"""Importing keypoint_moseq explains a cache folder that platformdirs refuses.

pynwb asks platformdirs for a cache folder when it is imported, and
platformdirs 4.14.8 and later raise a PermissionError if another user could
change a folder on the path to it. keypoint_moseq.io imports pynwb, and
replaces that PermissionError with a CacheFolderPermissionError that explains
it and links to the FAQ. A PermissionError from anywhere else passes through
unchanged.

Python caches imports, so each test imports the keypoint_moseq under test in a
new Python process, run from a temporary directory, with every location
platformdirs reads (HOME, XDG_CACHE_HOME, LOCALAPPDATA) in a temporary
directory, so the real cache is not touched.
"""

import json
import os
import subprocess
import sys

import platformdirs
import pytest
from packaging.version import Version

import keypoint_moseq
from keypoint_moseq.io import CACHE_FOLDER_FAQ

ERROR_TYPE = "keypoint_moseq.io.CacheFolderPermissionError"

REPORT = """
import json
{prelude}
try:
    import keypoint_moseq
except BaseException as error:
    cause = error.__cause__
    print(json.dumps({{
        "type": f"{{type(error).__module__}}.{{type(error).__qualname__}}",
        "is_permission_error": isinstance(error, PermissionError),
        "message": str(error),
        "cause_type": type(cause).__name__ if cause is not None else None,
        "cause_message": str(cause) if cause is not None else None,
    }}))
    raise
print(json.dumps(None))
"""

# Makes the cache folder lookup that pynwb runs when imported raise
# PermissionError(MESSAGE) from a function that belongs to the module MODULE.
REFUSE_CACHE_FOLDER = """
import platformdirs
namespace = {"__name__": MODULE, "message": MESSAGE}
exec("def refuse(self):\\n    raise PermissionError(message)", namespace)
platformdirs.PlatformDirs.user_cache_path = property(namespace["refuse"])
"""


def import_kpms(tmp_path, prelude="", **env_vars):
    """Import keypoint_moseq in a new process. Returns a report of the error
    the import raised (None if it succeeded) and the process's stderr."""
    env = dict(
        os.environ,
        HOME=str(tmp_path / "home"),
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        LOCALAPPDATA=str(tmp_path / "localappdata"),
    )
    # the keypoint_moseq under test, wherever it is imported from
    kpms_parent = os.path.dirname(os.path.dirname(keypoint_moseq.__file__))
    env["PYTHONPATH"] = os.pathsep.join([kpms_parent, env.get("PYTHONPATH", "")])
    env.update(env_vars)
    result = subprocess.run(
        [sys.executable, "-c", REPORT.format(prelude=prelude)],
        env=env, cwd=tmp_path, capture_output=True, text=True,
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])
    return report, result.stderr


def refuse_cache_folder(module, message):
    return f"MODULE = {module!r}\nMESSAGE = {message!r}\n" + REFUSE_CACHE_FOLDER


def last_traceback(stderr):
    """The last traceback in `stderr`: the one for the error the user sees."""
    return stderr.split("Traceback (most recent call last):")[-1]


def assert_explained(report, stderr):
    assert report["type"] == ERROR_TYPE
    assert report["is_permission_error"]
    assert report["cause_type"] == "PermissionError"
    message = report["message"]
    assert "pynwb" in message and "platformdirs refused the path" in message
    assert f"    {report['cause_message']}\n" in message  # the original, quoted
    assert "XDG_CACHE_HOME" in message
    assert CACHE_FOLDER_FAQ in message
    assert "The above exception was the direct cause" in stderr
    assert f"{ERROR_TYPE}: " in last_traceback(stderr)


@pytest.mark.skipif(
    sys.platform == "win32", reason="platformdirs checks folders only on POSIX"
)
@pytest.mark.skipif(
    Version(platformdirs.__version__) < Version("4.14.8"),
    reason="platformdirs checks the folders on the cache path from 4.14.8",
)
def test_a_world_writable_cache_folder_gets_an_explained_error(tmp_path):
    # Writable by everyone, without the sticky bit that /tmp has. Where a folder
    # above tmp_path already fails platformdirs' check, as on some shared
    # storage, platformdirs refuses that folder instead.
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o777)

    report, stderr = import_kpms(tmp_path, XDG_CACHE_HOME=str(shared / "cache"))

    assert report is not None, "keypoint_moseq imported"
    assert_explained(report, stderr)


def test_a_permission_error_from_platformdirs_gets_an_explained_error(tmp_path):
    problem = "/shared/lab/alice, owned by uid 12345"
    prelude = refuse_cache_folder("platformdirs._paths", problem)

    report, stderr = import_kpms(tmp_path, prelude)

    assert_explained(report, stderr)
    assert report["cause_message"] == problem
    assert f"Your cache folder is {tmp_path / 'cache'}" in report["message"]


def test_a_permission_error_from_elsewhere_passes_through_unchanged(tmp_path):
    problem = "[Errno 13] Permission denied: '/somewhere'"
    prelude = refuse_cache_folder("pynwb.simulated", problem)

    report, stderr = import_kpms(tmp_path, prelude)

    assert report == {
        "type": "builtins.PermissionError",
        "is_permission_error": True,
        "message": problem,
        "cause_type": None,
        "cause_message": None,
    }
    assert "CacheFolderPermissionError" not in stderr
    assert stderr.rstrip().splitlines()[-1] == f"PermissionError: {problem}"
