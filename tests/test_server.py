"""What goes to Modal: the GPU server's definition and the script that deploys it. Modal is a stand-in, nothing is run."""

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from server.gateway import manage  # noqa: E402


def load(path: str, modal: mock.MagicMock):
    """A file under server/, imported with `modal` in the place of the Modal library."""
    spec = importlib.util.spec_from_file_location(f"_{Path(path).stem}", REPO / path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modal=modal):
        spec.loader.exec_module(module)
    return module


class GpuServer(unittest.TestCase):
    def define(self, **env: str) -> tuple[mock.MagicMock, object]:
        modal = mock.MagicMock()
        modal.App.return_value.function.return_value = lambda f: f
        modal.concurrent.return_value = modal.web_server.return_value = lambda f: f
        with mock.patch.dict(os.environ, env):
            if not env:
                os.environ.pop("GHOSTDRAFT_GPU_LABEL", None)
            return modal, load("server/modal_app.py", modal)

    def test_vllm_sizes_its_own_cache(self) -> None:
        modal, app = self.define()
        with mock.patch.object(app.subprocess, "Popen") as popen, mock.patch.dict(os.environ, GHOSTDRAFT_API_KEY="k"):
            app.serve()
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "8192")
        self.assertNotIn("--gpu-memory-utilization", cmd)
        self.assertNotIn("VLLM_USE_V1", str(modal.mock_calls))

    def test_the_address_is_the_label_deploy_passes(self) -> None:
        modal, _ = self.define(GHOSTDRAFT_GPU_LABEL="gd-abc")
        self.assertEqual(modal.web_server.call_args.kwargs["label"], "gd-abc")

    def test_without_a_label_modal_names_the_address(self) -> None:
        modal, _ = self.define()
        self.assertIsNone(modal.web_server.call_args.kwargs["label"])


class Deploy(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.env, self.gateway = self.home / ".env", self.home / "gateway.env"
        self.deploy = load("server/deploy.py", mock.MagicMock())
        for name, value in (("HOME", self.home), ("ENV_FILE", self.env), ("GATEWAY_FILE", self.gateway)):
            patch = mock.patch.object(self.deploy, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.calls: list[tuple[list[str], str | None]] = []  # the command, and the label it saw

    def run_deploy(self, *argv: str) -> str:
        """Returns what it printed. Every `modal` command is only recorded, in self.calls."""
        def run(cmd, **_kw):
            self.calls.append((cmd[3:], os.environ.get("GHOSTDRAFT_GPU_LABEL")))

        def url() -> str:
            return f"https://me--{next(label for cmd, label in self.calls if cmd[0] == 'deploy')}.modal.run"

        modal, out = mock.MagicMock(), io.StringIO()
        modal.Function.from_name.return_value.get_web_url.side_effect = url
        self.calls.clear()
        with mock.patch.object(self.deploy.subprocess, "run", run), mock.patch.dict(sys.modules, modal=modal), \
                mock.patch.dict(os.environ), contextlib.redirect_stdout(out):
            self.deploy.main(list(argv))
        return out.getvalue()

    def secret_key(self) -> str:
        cmd = next(cmd for cmd, _ in self.calls if cmd[:2] == ["secret", "create"])
        return next(a for a in cmd if a.startswith("GHOSTDRAFT_API_KEY=")).split("=", 1)[1]

    def test_deploying_again_keeps_the_key_and_the_address(self) -> None:
        self.run_deploy()
        first, key = self.deploy.read(self.env), self.secret_key()
        self.assertRegex(first["GHOSTDRAFT_GPU_LABEL"], r"^gd-[0-9a-f]{20}$")
        self.assertEqual(first["GHOSTDRAFT_BASE_URL"], f"https://me--{first['GHOSTDRAFT_GPU_LABEL']}.modal.run")
        self.assertEqual(first["GHOSTDRAFT_API_KEY"], key)
        self.assertEqual(self.env.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.gateway.stat().st_mode & 0o777, 0o600)
        self.run_deploy()
        self.assertEqual((self.deploy.read(self.env), self.secret_key()), (first, key))
        self.assertEqual({label for _, label in self.calls}, {first["GHOSTDRAFT_GPU_LABEL"]})  # no command guesses one
        self.assertEqual(self.deploy.read(self.home / ".env.bak"), first)

    def test_an_owner_who_uses_a_code_keeps_it_and_the_gpu_keeps_its_key(self) -> None:
        self.env.write_text("GHOSTDRAFT_BASE_URL=https://door\nGHOSTDRAFT_API_KEY=gd_owner_1\n", encoding="utf-8")
        self.gateway.write_text("CODE_SECRET=s\nADDRESS=https://door\nGPU_URL=https://old\nGPU_KEY=master\n", encoding="utf-8")
        before = self.env.read_text(encoding="utf-8")
        self.assertIn("scripts/admin deploy", self.run_deploy())
        self.assertEqual(self.secret_key(), "master")
        self.assertEqual(self.env.read_text(encoding="utf-8"), before)
        mine = self.deploy.read(self.gateway)
        self.assertEqual((mine["CODE_SECRET"], mine["ADDRESS"], mine["GPU_KEY"]), ("s", "https://door", "master"))
        self.assertEqual(mine["GPU_URL"], f"https://me--{mine['GPU_LABEL']}.modal.run")
        with mock.patch.object(manage, "HOME", self.home):  # what `scripts/admin deploy` then gives the gateway
            self.assertEqual(manage.gpu_settings(mine), {"GPU_URL": mine["GPU_URL"], "GPU_KEY": "master"})

    def test_the_gateways_copy_of_the_key_comes_first(self) -> None:
        self.env.write_text("GHOSTDRAFT_API_KEY=stale\n", encoding="utf-8")
        self.gateway.write_text("GPU_KEY=master\n", encoding="utf-8")
        self.run_deploy()
        self.assertEqual(self.secret_key(), "master")

    def test_it_stops_before_changing_anything_if_the_key_is_not_known(self) -> None:
        for env, gateway in (("GHOSTDRAFT_API_KEY=gd_owner_1\n", ""),
                             ("GHOSTDRAFT_API_KEY=gd_owner_1\n", "CODE_SECRET=s\nGPU_KEY=gd_owner_1\n"),
                             ("", "CODE_SECRET=s\n")):
            self.env.write_text(env, encoding="utf-8")
            self.gateway.write_text(gateway, encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "--new-key"):
                self.run_deploy()
            self.assertEqual(self.calls, [])
            self.assertEqual((self.env.read_text(encoding="utf-8"), self.gateway.read_text(encoding="utf-8")), (env, gateway))

    def test_a_new_key_only_when_asked(self) -> None:
        self.run_deploy()
        key, label = self.secret_key(), self.deploy.read(self.env)["GHOSTDRAFT_GPU_LABEL"]
        self.run_deploy("--new-key")
        self.assertNotEqual(self.secret_key(), key)
        self.assertEqual(self.deploy.read(self.env)["GHOSTDRAFT_API_KEY"], self.secret_key())
        self.assertEqual(self.deploy.read(self.gateway)["GPU_KEY"], self.secret_key())
        self.assertEqual(self.deploy.read(self.env)["GHOSTDRAFT_GPU_LABEL"], label)


if __name__ == "__main__":
    unittest.main()
