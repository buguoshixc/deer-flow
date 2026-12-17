import base64
import hashlib
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deerflow.storage import BlobRef, BlobWriteError
from deerflow.tools.builtins.view_image_tool import view_image_tool

view_image_module = importlib.import_module("deerflow.tools.builtins.view_image_tool")

PNG_BYTES = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

# Minimal 1x1 transparent GIF (starts with the "GIF89a" magic bytes).
GIF_BYTES = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


def _make_thread_data(tmp_path: Path) -> dict[str, str]:
    user_data = tmp_path / "threads" / "thread-1" / "user-data"
    workspace = user_data / "workspace"
    uploads = user_data / "uploads"
    outputs = user_data / "outputs"
    for directory in (workspace, uploads, outputs):
        directory.mkdir(parents=True)

    return {
        "workspace_path": str(workspace),
        "uploads_path": str(uploads),
        "outputs_path": str(outputs),
    }


def _make_runtime(thread_data: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        state={"thread_data": thread_data},
        context={"thread_id": "thread-1"},
        config={},
    )


def _message_content(result) -> str:
    return result.update["messages"][0].content


def test_view_image_rejects_external_absolute_path(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    outside_image = tmp_path / "outside.png"
    outside_image.write_bytes(PNG_BYTES)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path=str(outside_image),
        tool_call_id="tc-external",
    )

    assert "Only image paths under /mnt/user-data" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_reads_virtual_uploads_path(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "sample.png"
    image_path.write_bytes(PNG_BYTES)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/sample.png",
        tool_call_id="tc-uploads",
    )

    assert _message_content(result) == "Successfully read image"
    viewed_image = result.update["viewed_images"]["/mnt/user-data/uploads/sample.png"]
    assert viewed_image["mime_type"] == "image/png"
    assert viewed_image["size"] == len(PNG_BYTES)
    assert viewed_image["actual_path"] == str(image_path)


def test_view_image_persists_blob_ref_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "shared.png"
    image_path.write_bytes(PNG_BYTES)
    calls: list[dict] = []

    class RecordingStore:
        def put_bytes(self, data: bytes, **kwargs) -> BlobRef:
            calls.append({"data": data, **kwargs})
            return BlobRef(
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
                kind=kwargs["kind"],
                content_type=kwargs["content_type"],
            )

    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: RecordingStore())

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/shared.png",
        tool_call_id="tc-shared",
    )

    assert _message_content(result) == "Successfully read image"
    metadata = result.update["viewed_images"]["/mnt/user-data/uploads/shared.png"]
    assert metadata["blob_ref"] == {
        "sha256": hashlib.sha256(PNG_BYTES).hexdigest(),
        "size": len(PNG_BYTES),
        "kind": "viewed-image",
        "content_type": "image/png",
    }
    assert calls == [
        {
            "data": PNG_BYTES,
            "kind": "viewed-image",
            "content_type": "image/png",
            "thread_id": "thread-1",
        }
    ]


def test_view_image_does_not_claim_success_when_configured_blob_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "shared.png"
    image_path.write_bytes(PNG_BYTES)

    class FailingStore:
        def put_bytes(self, data: bytes, **kwargs) -> BlobRef:
            raise BlobWriteError("backend detail must not reach the model")

    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: FailingStore())

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/shared.png",
        tool_call_id="tc-shared-failure",
    )

    assert _message_content(result) == "Error: Failed to persist image in shared blob storage"
    assert "viewed_images" not in result.update
    assert "backend detail" not in _message_content(result)


def test_view_image_returns_generic_error_when_blob_store_factory_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "shared.png"
    image_path.write_bytes(PNG_BYTES)

    def fail_to_resolve_store():
        raise ValueError("misconfigured backend detail must not reach the model")

    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", fail_to_resolve_store)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/shared.png",
        tool_call_id="tc-shared-factory-failure",
    )

    assert _message_content(result) == "Error: Failed to persist image in shared blob storage"
    assert "viewed_images" not in result.update
    assert "misconfigured backend detail" not in _message_content(result)


def test_view_image_returns_generic_error_when_backend_leaks_raw_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "shared.png"
    image_path.write_bytes(PNG_BYTES)

    class FailingStore:
        def put_bytes(self, data: bytes, **kwargs) -> BlobRef:
            raise RuntimeError("raw SDK detail must not reach the model")

    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: FailingStore())

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/shared.png",
        tool_call_id="tc-shared-raw-failure",
    )

    assert _message_content(result) == "Error: Failed to persist image in shared blob storage"
    assert "viewed_images" not in result.update
    assert "raw SDK detail" not in _message_content(result)


def test_view_image_reads_gif(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "animation.gif"
    image_path.write_bytes(GIF_BYTES)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/animation.gif",
        tool_call_id="tc-gif",
    )

    assert _message_content(result) == "Successfully read image"
    viewed_image = result.update["viewed_images"]["/mnt/user-data/uploads/animation.gif"]
    assert viewed_image["mime_type"] == "image/gif"
    assert viewed_image["size"] == len(GIF_BYTES)


def test_view_image_rejects_spoofed_extension(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "not-really.png"
    image_path.write_bytes(b"not an image")

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/not-really.png",
        tool_call_id="tc-spoofed",
    )

    assert "contents do not match" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_rejects_mismatched_magic_bytes(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "jpeg-named-png.png"
    image_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/jpeg-named-png.png",
        tool_call_id="tc-mismatch",
    )

    assert "file extension indicates image/png" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_rejects_oversized_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "sample.png"
    image_path.write_bytes(PNG_BYTES)
    monkeypatch.setattr(view_image_module, "_MAX_IMAGE_BYTES", len(PNG_BYTES) - 1)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/sample.png",
        tool_call_id="tc-oversized",
    )

    assert "Image file is too large" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_sanitizes_read_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    thread_data = _make_thread_data(tmp_path)
    image_path = Path(thread_data["uploads_path"]) / "sample.png"
    image_path.write_bytes(PNG_BYTES)

    def _open(*args, **kwargs):
        raise PermissionError(f"permission denied: {image_path}")

    monkeypatch.setattr("builtins.open", _open)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/sample.png",
        tool_call_id="tc-read-error",
    )

    message = _message_content(result)
    assert "Error reading image file" in message
    assert str(image_path) not in message
    assert str(Path(thread_data["uploads_path"])) not in message
    assert "/mnt/user-data/uploads/sample.png" in message
    assert result.update["messages"][0].status == "error"
    assert "viewed_images" not in result.update


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_view_image_rejects_uploads_symlink_escape(tmp_path: Path) -> None:
    thread_data = _make_thread_data(tmp_path)
    outside_image = tmp_path / "outside-target.png"
    outside_image.write_bytes(PNG_BYTES)

    link_path = Path(thread_data["uploads_path"]) / "escape.png"
    try:
        link_path.symlink_to(outside_image)
    except OSError as exc:
        pytest.skip(f"symlink creation failed: {exc}")

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/user-data/uploads/escape.png",
        tool_call_id="tc-symlink",
    )

    assert "path traversal" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_reads_custom_readonly_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "superagent-media"
    media_dir.mkdir()
    media_image = media_dir / "photo.png"
    media_image.write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/superagent-media/photo.png",
        tool_call_id="tc-custom-ro",
    )

    assert _message_content(result) == "Successfully read image"
    viewed_image = result.update["viewed_images"]["/mnt/superagent-media/photo.png"]
    assert viewed_image["mime_type"] == "image/png"
    assert viewed_image["size"] == len(PNG_BYTES)
    assert viewed_image["actual_path"] == str(media_image.resolve())


def test_view_image_reads_custom_readwrite_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "rw-media"
    media_dir.mkdir()
    media_image = media_dir / "diagram.png"
    media_image.write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/rw-media", read_only=False)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/rw-media/diagram.png",
        tool_call_id="tc-custom-rw",
    )

    assert _message_content(result) == "Successfully read image"
    assert result.update["viewed_images"]["/mnt/rw-media/diagram.png"]["actual_path"] == str(media_image.resolve())


def test_view_image_reads_custom_readonly_mount_via_local_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig
    from deerflow.sandbox.local.local_sandbox import LocalSandbox, PathMapping

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "superagent-media"
    media_dir.mkdir()
    media_image = media_dir / "photo.png"
    media_image.write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    sandbox = LocalSandbox(
        "local-1",
        [
            PathMapping(container_path="/mnt/user-data/uploads", local_path=thread_data["uploads_path"], read_only=False),
            PathMapping(container_path="/mnt/superagent-media", local_path=str(media_dir), read_only=True),
        ],
    )
    monkeypatch.setattr("deerflow.sandbox.sandbox_provider.get_sandbox_provider", lambda: SimpleNamespace(get=lambda sid: sandbox if sid == "local-1" else None))

    runtime = SimpleNamespace(
        state={"thread_data": thread_data, "sandbox": {"sandbox_id": "local-1"}},
        context={"thread_id": "thread-1"},
        config={},
    )
    result = view_image_tool.func(
        runtime=runtime,
        image_path="/mnt/superagent-media/photo.png",
        tool_call_id="tc-custom-local-sandbox",
    )

    assert _message_content(result) == "Successfully read image"
    viewed_image = result.update["viewed_images"]["/mnt/superagent-media/photo.png"]
    assert viewed_image["source_sandbox_id"] == "local-1"
    assert viewed_image["actual_path"] == str(media_image.resolve())


def test_view_image_reads_custom_mount_via_remote_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    remote_mounts = [VolumeMountConfig(host_path="/nonexistent/docker-host/media", container_path="/mnt/remote-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: [])
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=remote_mounts)),
    )

    downloads: list[str] = []

    class _RemoteSandbox:
        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            downloads.append(path)
            return PNG_BYTES

    remote = _RemoteSandbox()
    monkeypatch.setattr("deerflow.sandbox.sandbox_provider.get_sandbox_provider", lambda: SimpleNamespace(get=lambda sid: remote if sid == "remote-1" else None))

    runtime = SimpleNamespace(
        state={"thread_data": thread_data, "sandbox": {"sandbox_id": "remote-1"}},
        context={"thread_id": "thread-1"},
        config={},
    )
    result = view_image_tool.func(
        runtime=runtime,
        image_path="/mnt/remote-media/photo.png",
        tool_call_id="tc-custom-remote",
    )

    assert _message_content(result) == "Successfully read image"
    assert downloads == ["/mnt/remote-media/photo.png"]
    viewed_image = result.update["viewed_images"]["/mnt/remote-media/photo.png"]
    assert viewed_image["source_sandbox_id"] == "remote-1"
    assert viewed_image["actual_path"] == ""


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_view_image_keeps_remote_custom_mount_virtual_when_host_path_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Remote sandboxes must resolve custom-mount symlinks in the container namespace, not the Gateway host."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    # Container-namespace symlink: valid inside the container (/mnt/media/original.png),
    # but resolves outside media_dir on the Gateway host.
    link_path = media_dir / "photo.png"
    try:
        link_path.symlink_to("/mnt/media/original.png")
    except OSError as exc:
        pytest.skip(f"symlink creation failed: {exc}")

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=mounts)),
    )

    downloads: list[str] = []

    class _RemoteSandbox:
        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            downloads.append(path)
            return PNG_BYTES

    remote = _RemoteSandbox()
    monkeypatch.setattr("deerflow.sandbox.sandbox_provider.get_sandbox_provider", lambda: SimpleNamespace(get=lambda sid: remote if sid == "remote-1" else None))

    runtime = SimpleNamespace(
        state={"thread_data": thread_data, "sandbox": {"sandbox_id": "remote-1"}},
        context={"thread_id": "thread-1"},
        config={},
    )
    result = view_image_tool.func(
        runtime=runtime,
        image_path="/mnt/media/photo.png",
        tool_call_id="tc-remote-container-symlink",
    )

    assert _message_content(result) == "Successfully read image"
    assert downloads == ["/mnt/media/photo.png"]
    viewed_image = result.update["viewed_images"]["/mnt/media/photo.png"]
    assert viewed_image["source_sandbox_id"] == "remote-1"
    assert viewed_image["actual_path"] == ""


def test_view_image_fails_closed_for_missing_remote_sandbox_custom_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When a missing remote sandbox cannot be recovered, custom mounts must not fall back to the Gateway host."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.exceptions import SandboxRuntimeError
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    (media_dir / "photo.png").write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=mounts)),
    )

    def _fail_host_resolution(_path: str) -> str:
        raise AssertionError("missing remote sandbox must not resolve the Gateway host custom mount")

    monkeypatch.setattr("deerflow.sandbox.tools.resolve_and_validate_custom_mount_path", _fail_host_resolution)
    acquire_calls: list[str | None] = []

    class _FailingRecoveryProvider(SandboxProvider):
        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(thread_id)
            raise SandboxRuntimeError("remote recovery failed")

        def get(self, sandbox_id: str):
            return None

        def release(self, sandbox_id: str) -> None:
            pass

    set_sandbox_provider(_FailingRecoveryProvider())
    try:
        runtime = SimpleNamespace(
            state={"thread_data": thread_data, "sandbox": {"sandbox_id": "remote-missing"}},
            context={"thread_id": "thread-1", "user_id": "user-1"},
            config={},
        )
        result = view_image_tool.func(
            runtime=runtime,
            image_path="/mnt/media/photo.png",
            tool_call_id="tc-remote-missing",
        )
    finally:
        reset_sandbox_provider()

    message = result.update["messages"][0]
    assert message.status == "error"
    assert "remote recovery failed" in message.content
    assert acquire_calls == ["thread-1"]
    assert "sandbox" not in result.update
    assert "viewed_images" not in result.update


def test_view_image_rejects_custom_mount_dotdot_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    (tmp_path / "secret.png").write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/superagent-media/../secret.png",
        tool_call_id="tc-custom-dotdot",
    )

    assert "path traversal" in _message_content(result)
    assert "viewed_images" not in result.update


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_view_image_rejects_custom_mount_symlink_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    outside_image = tmp_path / "outside.png"
    outside_image.write_bytes(PNG_BYTES)
    link_path = media_dir / "escape.png"
    try:
        link_path.symlink_to(outside_image)
    except OSError as exc:
        pytest.skip(f"symlink creation failed: {exc}")

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/superagent-media/escape.png",
        tool_call_id="tc-custom-symlink",
    )

    assert "path traversal" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_rejects_unmounted_path_even_with_custom_mounts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    outside_image = tmp_path / "outside.png"
    outside_image.write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    for disallowed in (str(outside_image), "/mnt/other-media/photo.png", "/mnt/superagent-media-evil/photo.png"):
        result = view_image_tool.func(
            runtime=_make_runtime(thread_data),
            image_path=disallowed,
            tool_call_id="tc-unmounted",
        )
        assert "Only image paths under /mnt/user-data" in _message_content(result)
        assert "viewed_images" not in result.update


def test_view_image_rejects_directory_in_custom_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    (media_dir / "fake.png").mkdir(parents=True)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/superagent-media/fake.png",
        tool_call_id="tc-custom-dir",
    )

    assert "Path is not a file" in _message_content(result)
    assert "viewed_images" not in result.update


def test_view_image_sanitizes_custom_mount_read_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.config.sandbox_config import VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "secret-host-media"
    media_dir.mkdir()
    media_image = media_dir / "photo.png"
    media_image.write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/superagent-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)

    def _open(*args, **kwargs):
        raise PermissionError(f"permission denied: {media_image.resolve()}")

    monkeypatch.setattr("builtins.open", _open)

    result = view_image_tool.func(
        runtime=_make_runtime(thread_data),
        image_path="/mnt/superagent-media/photo.png",
        tool_call_id="tc-custom-error",
    )

    message = _message_content(result)
    assert "Error reading image file" in message
    assert str(media_dir) not in message
    assert str(media_dir.resolve()) not in message
    assert "/mnt/superagent-media/photo.png" in message
    assert "viewed_images" not in result.update


def _make_stub_remote_sandbox(sandbox_id: str, downloads: list[str], *, download_error: Exception | None = None):
    from deerflow.sandbox.sandbox import Sandbox

    class _StubRemoteSandbox(Sandbox):
        def execute_command(self, command: str, env: dict[str, str] | None = None, timeout: float | None = None) -> str:
            raise NotImplementedError

        def list_dir(self, path: str, max_depth: int = 2) -> list[str]:
            raise NotImplementedError

        def glob(self, path: str, pattern: str, *, max_results: int = 200):
            raise NotImplementedError

        def grep(self, path: str, pattern: str, *, glob: str | None = None, literal: bool = False, case_sensitive: bool = False, max_results: int = 100):
            raise NotImplementedError

        def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
            raise NotImplementedError

        def write_file(self, path: str, content: str, append: bool = False) -> None:
            raise NotImplementedError

        def update_file(self, path: str, content: bytes) -> None:
            raise NotImplementedError

        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            downloads.append(path)
            if download_error is not None:
                raise download_error
            return PNG_BYTES

    return _StubRemoteSandbox(sandbox_id)


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_view_image_acquires_remote_sandbox_on_first_call_custom_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    """First-call view_image on a remote custom mount acquires the sandbox on demand."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.sandbox import Sandbox
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    remote_mounts = [VolumeMountConfig(host_path="/nonexistent/docker-host/media", container_path="/mnt/remote-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: [])
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=remote_mounts)),
    )
    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: None)

    downloads: list[str] = []
    acquire_calls: list[tuple[str, str | None, str | None]] = []

    class _StubRemoteProvider(SandboxProvider):
        def __init__(self) -> None:
            self._sandbox = _make_stub_remote_sandbox("remote-first-1", downloads)

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(("sync", thread_id, user_id))
            return self._sandbox.id

        async def acquire_async(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(("async", thread_id, user_id))
            return self._sandbox.id

        def get(self, sandbox_id: str) -> Sandbox | None:
            return self._sandbox if sandbox_id == self._sandbox.id else None

        def release(self, sandbox_id: str) -> None:
            pass

    set_sandbox_provider(_StubRemoteProvider())
    try:
        runtime = _make_runtime(thread_data)
        runtime.context["user_id"] = "user-1"
        if use_async:
            result = await view_image_tool.coroutine(
                runtime=runtime,
                image_path="/mnt/remote-media/photo.png",
                tool_call_id="tc-first-remote-async",
            )
        else:
            result = view_image_tool.func(
                runtime=runtime,
                image_path="/mnt/remote-media/photo.png",
                tool_call_id="tc-first-remote-sync",
            )
    finally:
        reset_sandbox_provider()

    assert _message_content(result) == "Successfully read image"
    assert acquire_calls == [("async" if use_async else "sync", "thread-1", "user-1")]
    assert downloads == ["/mnt/remote-media/photo.png"]
    assert runtime.state["sandbox"] == {"sandbox_id": "remote-first-1"}
    assert result.update["sandbox"] == {"sandbox_id": "remote-first-1"}
    viewed_image = result.update["viewed_images"]["/mnt/remote-media/photo.png"]
    assert viewed_image["source_sandbox_id"] == "remote-first-1"
    assert viewed_image["actual_path"] == ""
    assert viewed_image["mime_type"] == "image/png"
    assert viewed_image["size"] == len(PNG_BYTES)


def test_view_image_first_call_remote_acquire_failure_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When first-call remote acquisition fails, custom mounts must not fall back to the Gateway host."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.exceptions import SandboxRuntimeError
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    (media_dir / "photo.png").write_bytes(PNG_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=mounts)),
    )

    class _FailingRemoteProvider(SandboxProvider):
        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            raise SandboxRuntimeError("remote daemon unavailable")

        def get(self, sandbox_id: str):
            return None

        def release(self, sandbox_id: str) -> None:
            pass

    set_sandbox_provider(_FailingRemoteProvider())
    try:
        result = view_image_tool.func(
            runtime=_make_runtime(thread_data),
            image_path="/mnt/media/photo.png",
            tool_call_id="tc-first-remote-fail",
        )
    finally:
        reset_sandbox_provider()

    msg = result.update["messages"][0]
    assert msg.status == "error"
    assert "remote daemon unavailable" in msg.content
    assert "viewed_images" not in result.update
    assert "sandbox" not in result.update


def test_view_image_first_call_remote_skips_acquire_for_invalid_path_or_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disallowed paths, traversal, and unsupported extensions must not trigger remote acquire."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    remote_mounts = [VolumeMountConfig(host_path="/nonexistent/docker-host/media", container_path="/mnt/remote-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: [])
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=remote_mounts)),
    )

    acquire_calls: list[str | None] = []

    class _TrackingRemoteProvider(SandboxProvider):
        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(thread_id)
            return "remote-unexpected"

        def get(self, sandbox_id: str):
            return None

        def release(self, sandbox_id: str) -> None:
            pass

    set_sandbox_provider(_TrackingRemoteProvider())
    try:
        for bad_path, expected_fragment in (
            ("/etc/passwd", "Only image paths under /mnt/user-data"),
            ("/mnt/remote-media/../secret.png", "path traversal"),
            ("/mnt/remote-media/notes.txt", "Unsupported image format"),
        ):
            result = view_image_tool.func(
                runtime=_make_runtime(thread_data),
                image_path=bad_path,
                tool_call_id="tc-skip-acquire",
            )
            assert expected_fragment in _message_content(result)
            assert "viewed_images" not in result.update
    finally:
        reset_sandbox_provider()

    assert acquire_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_view_image_user_data_upload_skips_remote_acquire_with_remote_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    """First-call uploads preserve thread-local reads even when a remote provider is configured."""
    from deerflow.config.sandbox_config import SandboxConfig
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    upload_file = Path(thread_data["uploads_path"]) / "sample.png"
    upload_file.write_bytes(PNG_BYTES)
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider")),
    )
    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: None)

    downloads: list[str] = []
    acquire_calls: list[tuple[str, str | None, str | None]] = []

    class _StubRemoteProvider(SandboxProvider):
        def __init__(self) -> None:
            self._sandbox = _make_stub_remote_sandbox("remote-upload-1", downloads)

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(("sync", thread_id, user_id))
            return self._sandbox.id

        async def acquire_async(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquire_calls.append(("async", thread_id, user_id))
            return self._sandbox.id

        def get(self, sandbox_id: str):
            return self._sandbox if sandbox_id == self._sandbox.id else None

        def release(self, sandbox_id: str) -> None:
            pass

    set_sandbox_provider(_StubRemoteProvider())
    try:
        runtime = _make_runtime(thread_data)
        runtime.context["user_id"] = "user-1"
        if use_async:
            result = await view_image_tool.coroutine(
                runtime=runtime,
                image_path="/mnt/user-data/uploads/sample.png",
                tool_call_id="tc-upload-remote-async",
            )
        else:
            result = view_image_tool.func(
                runtime=runtime,
                image_path="/mnt/user-data/uploads/sample.png",
                tool_call_id="tc-upload-remote-sync",
            )
    finally:
        reset_sandbox_provider()

    assert _message_content(result) == "Successfully read image"
    assert acquire_calls == []
    assert downloads == []
    assert "sandbox" not in result.update
    viewed_image = result.update["viewed_images"]["/mnt/user-data/uploads/sample.png"]
    assert viewed_image["actual_path"] == str(upload_file)
    assert viewed_image["mime_type"] == "image/png"
    assert viewed_image["size"] == len(PNG_BYTES)
    assert "source_sandbox_id" not in viewed_image


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_view_image_reacquires_remote_sandbox_for_custom_mount_when_checkpointed_client_is_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    """A checkpointed remote sandbox id without a live handle is reacquired for custom mounts."""
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.sandbox import Sandbox
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    thread_data = _make_thread_data(tmp_path)
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    # A decoy image on the Gateway host; the remote sandbox has different bytes.
    (media_dir / "photo.png").write_bytes(GIF_BYTES)

    mounts = [VolumeMountConfig(host_path=str(media_dir), container_path="/mnt/media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: mounts)
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=mounts)),
    )
    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: None)

    def _fail_host_resolution(_path: str) -> str:
        raise AssertionError("remote custom-mount image must not resolve the Gateway host path")

    monkeypatch.setattr("deerflow.sandbox.tools.resolve_and_validate_custom_mount_path", _fail_host_resolution)

    downloads: list[str] = []
    get_lookups: list[str] = []
    acquire_calls: list[tuple[str, str | None, str | None]] = []

    class _ReacquiringProvider(SandboxProvider):
        def __init__(self) -> None:
            self._sandboxes: dict[str, Sandbox] = {}
            self._next_id = 0

        def _acquire(self, kind: str, thread_id: str | None, user_id: str | None) -> str:
            acquire_calls.append((kind, thread_id, user_id))
            self._next_id += 1
            sandbox_id = f"remote-reacquired-{self._next_id}"
            self._sandboxes[sandbox_id] = _make_stub_remote_sandbox(sandbox_id, downloads)
            return sandbox_id

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            return self._acquire("sync", thread_id, user_id)

        async def acquire_async(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            return self._acquire("async", thread_id, user_id)

        def get(self, sandbox_id: str):
            get_lookups.append(sandbox_id)
            return self._sandboxes.get(sandbox_id)

        def release(self, sandbox_id: str) -> None:
            self._sandboxes.pop(sandbox_id, None)

    set_sandbox_provider(_ReacquiringProvider())
    try:
        runtime = _make_runtime(thread_data)
        runtime.state["sandbox"] = {"sandbox_id": "remote-checkpointed-gone"}
        runtime.context["user_id"] = "user-1"
        if use_async:
            result = await view_image_tool.coroutine(
                runtime=runtime,
                image_path="/mnt/media/photo.png",
                tool_call_id="tc-reacquire-async",
            )
        else:
            result = view_image_tool.func(
                runtime=runtime,
                image_path="/mnt/media/photo.png",
                tool_call_id="tc-reacquire-sync",
            )
    finally:
        reset_sandbox_provider()

    path = "/mnt/media/photo.png"
    assert _message_content(result) == "Successfully read image"
    assert acquire_calls == [("async" if use_async else "sync", "thread-1", "user-1")]
    assert "remote-checkpointed-gone" in get_lookups
    assert downloads == [path]
    assert runtime.state["sandbox"] == {"sandbox_id": "remote-reacquired-1"}
    assert result.update["sandbox"] == {"sandbox_id": "remote-reacquired-1"}
    viewed_image = result.update["viewed_images"][path]
    assert viewed_image["source_sandbox_id"] == "remote-reacquired-1"
    assert viewed_image["actual_path"] == ""
    assert viewed_image["mime_type"] == "image/png"
    assert viewed_image["sha256"] == hashlib.sha256(PNG_BYTES).hexdigest()


def test_view_image_marks_remote_download_failure_as_error_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig

    thread_data = _make_thread_data(tmp_path)
    mounts = [VolumeMountConfig(host_path="/nonexistent/remote-host/media", container_path="/mnt/remote-media", read_only=True)]
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: [])
    monkeypatch.setattr(
        "deerflow.config.get_app_config",
        lambda: SimpleNamespace(sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=mounts)),
    )

    class _FailingDownloadSandbox:
        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            raise OSError("remote download unavailable")

    remote = _FailingDownloadSandbox()
    monkeypatch.setattr(
        "deerflow.sandbox.sandbox_provider.get_sandbox_provider",
        lambda: SimpleNamespace(get=lambda sandbox_id: remote if sandbox_id == "remote-error" else None),
    )
    runtime = SimpleNamespace(
        state={"thread_data": thread_data, "sandbox": {"sandbox_id": "remote-error"}},
        context={"thread_id": "thread-1"},
        config={},
    )
    result = view_image_tool.func(
        runtime=runtime,
        image_path="/mnt/remote-media/photo.png",
        tool_call_id="tc-remote-download-error",
    )

    message = result.update["messages"][0]
    assert message.status == "error"
    assert "Error reading image file:" in message.content
    assert "viewed_images" not in result.update


def test_deerflow_client_first_call_view_image_on_remote_custom_mount_reaches_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end DeerFlowClient check: view_image as the first tool call acquires a remote sandbox and delivers the image to the model."""
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from deerflow.client import DeerFlowClient
    from deerflow.config.app_config import AppConfig
    from deerflow.config.blob_storage_config import BlobStorageConfig
    from deerflow.config.database_config import DatabaseConfig
    from deerflow.config.model_config import ModelConfig
    from deerflow.config.paths import Paths
    from deerflow.config.sandbox_config import SandboxConfig, VolumeMountConfig
    from deerflow.sandbox.sandbox import Sandbox
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    remote_mounts = [VolumeMountConfig(host_path="/nonexistent/docker-host/media", container_path="/mnt/remote-media", read_only=True)]
    app_config = AppConfig(
        models=[
            ModelConfig(
                name="vision-model",
                display_name="Vision Model",
                use="langchain_openai:ChatOpenAI",
                model="vision-model",
                supports_vision=True,
                supports_thinking=False,
            )
        ],
        sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=remote_mounts),
        database=DatabaseConfig(backend="memory"),
    )
    paths = Paths(tmp_path / "deerflow-home")
    monkeypatch.setattr("deerflow.config.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.config.app_config.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.client.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.config.paths._paths", paths)
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: [])
    monkeypatch.setattr("deerflow.storage.manager.get_blob_storage_config", lambda: BlobStorageConfig(enabled=False))
    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: None)
    monkeypatch.setattr("deerflow.client.get_enabled_skills_for_config", lambda *args, **kwargs: [])
    monkeypatch.setattr("deerflow.runtime.checkpointer.get_checkpointer", lambda: None)

    acquired: list[str | None] = []
    released: list[str] = []
    downloads: list[str] = []
    model_inputs: list[list] = []

    class _StubRemoteProvider(SandboxProvider):
        def __init__(self) -> None:
            self._sandbox = _make_stub_remote_sandbox("remote-client-1", downloads)

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquired.append(thread_id)
            return self._sandbox.id

        def get(self, sandbox_id: str) -> Sandbox | None:
            return self._sandbox if sandbox_id == self._sandbox.id else None

        def release(self, sandbox_id: str) -> None:
            released.append(sandbox_id)

    class _RecordingVisionModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            model_inputs.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    fake_model = _RecordingVisionModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "view_image", "args": {"image_path": "/mnt/remote-media/photo.png"}, "id": "call-view-1"}],
            ),
            AIMessage(content="Image received."),
        ]
    )
    monkeypatch.setattr("deerflow.client.create_chat_model", lambda **kwargs: fake_model)

    set_sandbox_provider(_StubRemoteProvider())
    try:
        client = DeerFlowClient(
            model_name="vision-model",
            thinking_enabled=False,
            system_prompt="You are a vision test assistant.",
            interaction_mode="autonomous",
        )
        answer = client.chat("Inspect /mnt/remote-media/photo.png", thread_id="thread-remote-first")
    finally:
        reset_sandbox_provider()

    assert answer == "Image received."
    assert acquired == ["thread-remote-first"]
    assert released == ["remote-client-1"]
    assert downloads == ["/mnt/remote-media/photo.png", "/mnt/remote-media/photo.png"]
    assert len(model_inputs) == 2
    injected_blocks = model_inputs[-1][-1].content
    expected_url = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")
    assert [b["image_url"]["url"] for b in injected_blocks if isinstance(b, dict) and b.get("type") == "image_url"] == [expected_url]


def _make_vision_app_config(mounts=()):
    from deerflow.config.app_config import AppConfig
    from deerflow.config.database_config import DatabaseConfig
    from deerflow.config.model_config import ModelConfig
    from deerflow.config.sandbox_config import SandboxConfig

    return AppConfig(
        models=[
            ModelConfig(
                name="vision-model",
                display_name="Vision Model",
                use="langchain_openai:ChatOpenAI",
                model="vision-model",
                supports_vision=True,
                supports_thinking=False,
            )
        ],
        sandbox=SandboxConfig(use="deerflow.community.aio_sandbox:AioSandboxProvider", mounts=list(mounts)),
        database=DatabaseConfig(backend="memory"),
    )


def _patch_embedded_client_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_config, *, mounts=()):
    from deerflow.config.blob_storage_config import BlobStorageConfig
    from deerflow.config.paths import Paths

    paths = Paths(tmp_path / "deerflow-home")
    monkeypatch.setattr("deerflow.config.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.config.app_config.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.client.get_app_config", lambda: app_config)
    monkeypatch.setattr("deerflow.config.paths._paths", paths)
    monkeypatch.setattr("deerflow.sandbox.tools._get_custom_mounts", lambda: list(mounts))
    monkeypatch.setattr("deerflow.storage.manager.get_blob_storage_config", lambda: BlobStorageConfig(enabled=False))
    monkeypatch.setattr("deerflow.storage.get_blob_store_if_enabled", lambda: None)
    monkeypatch.setattr("deerflow.client.get_enabled_skills_for_config", lambda *args, **kwargs: [])
    monkeypatch.setattr("deerflow.runtime.checkpointer.get_checkpointer", lambda: None)
    return paths


def _make_recording_vision_model(responses, model_inputs):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class _RecordingVisionModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, *args, **kwargs):
            model_inputs.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    return _RecordingVisionModel(responses=responses)


def _injected_image_urls(messages) -> list[str]:
    if not messages:
        return []
    content = messages[-1].content
    if not isinstance(content, list):
        return []
    return [block["image_url"]["url"] for block in content if isinstance(block, dict) and block.get("type") == "image_url"]


def _png_data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def test_deerflow_client_first_call_view_image_on_uploaded_file_with_remote_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An uploaded file is read from the thread directory on the first tool call even with a remote provider."""
    from langchain_core.messages import AIMessage

    from deerflow.client import DeerFlowClient
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    app_config = _make_vision_app_config()
    _patch_embedded_client_env(tmp_path, monkeypatch, app_config)

    class _MissingRemoteSandbox:
        id = "remote-upload-client-1"

        def __init__(self) -> None:
            self.downloads: list[str] = []

        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            self.downloads.append(path)
            raise FileNotFoundError(path)

    class _StubRemoteProvider(SandboxProvider):
        def __init__(self) -> None:
            self.sandbox = _MissingRemoteSandbox()
            self.acquired: list[str | None] = []
            self.released: list[str] = []

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            self.acquired.append(thread_id)
            return self.sandbox.id

        def get(self, sandbox_id: str):
            return self.sandbox if sandbox_id == self.sandbox.id else None

        def release(self, sandbox_id: str) -> None:
            self.released.append(sandbox_id)

    source_image = tmp_path / "sample.png"
    source_image.write_bytes(PNG_BYTES)
    model_inputs: list[list] = []
    fake_model = _make_recording_vision_model(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "view_image", "args": {"image_path": "/mnt/user-data/uploads/sample.png"}, "id": "call-upload-view"}],
            ),
            AIMessage(content="Uploaded image received."),
        ],
        model_inputs,
    )
    monkeypatch.setattr("deerflow.client.create_chat_model", lambda **kwargs: fake_model)

    provider = _StubRemoteProvider()
    set_sandbox_provider(provider)
    try:
        client = DeerFlowClient(
            model_name="vision-model",
            thinking_enabled=False,
            system_prompt="You are a vision test assistant.",
            interaction_mode="autonomous",
        )
        uploaded = client.upload_files("thread-upload-first", [source_image])
        assert uploaded["success"] is True
        assert uploaded["files"][0]["virtual_path"] == "/mnt/user-data/uploads/sample.png"
        answer = client.chat("Inspect the uploaded image", thread_id="thread-upload-first")
    finally:
        reset_sandbox_provider()

    assert answer == "Uploaded image received."
    assert provider.acquired == []
    assert provider.released == []
    assert provider.sandbox.downloads == []
    assert len(model_inputs) == 2
    assert _injected_image_urls(model_inputs[-1]) == [_png_data_url(PNG_BYTES)]
    assert Path(uploaded["files"][0]["path"]).read_bytes() == PNG_BYTES


def test_deerflow_client_two_turn_view_image_reacquires_remote_custom_mount_after_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm-pool release between turns must trigger custom-mount reacquisition, never a host read."""
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from deerflow.agents.middlewares.view_image_middleware import ViewImageMiddleware
    from deerflow.client import DeerFlowClient
    from deerflow.config.sandbox_config import VolumeMountConfig
    from deerflow.sandbox.sandbox import Sandbox
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    image_one_bytes = PNG_BYTES
    image_two_bytes = PNG_BYTES + b"\x01\x02"
    host_decoy_bytes = b"\x89PNG\r\n\x1a\nhost-decoy"
    path_one = "/mnt/media/image-one.png"
    path_two = "/mnt/media/image-two.png"
    host_media_dir = tmp_path / "host-media"
    host_media_dir.mkdir()
    (host_media_dir / "image-one.png").write_bytes(host_decoy_bytes)
    (host_media_dir / "image-two.png").write_bytes(host_decoy_bytes)

    mounts = [VolumeMountConfig(host_path=str(host_media_dir), container_path="/mnt/media", read_only=True)]
    app_config = _make_vision_app_config(mounts)
    _patch_embedded_client_env(tmp_path, monkeypatch, app_config, mounts=mounts)

    def _fail_host_resolution(_path: str) -> str:
        raise AssertionError("remote custom-mount image must not resolve the Gateway host path")

    def _fail_host_read(cls, *args, **kwargs):
        raise AssertionError("remote custom-mount image must not read the Gateway host copy")

    monkeypatch.setattr("deerflow.sandbox.tools.resolve_and_validate_custom_mount_path", _fail_host_resolution)
    monkeypatch.setattr(ViewImageMiddleware, "_read_host_image_as_data_url", classmethod(_fail_host_read))

    remote_files = {path_one: image_one_bytes, path_two: image_two_bytes}
    downloaded: list[tuple[str, str]] = []
    acquired: list[str | None] = []
    released: list[str] = []

    class _TwoTurnRemoteSandbox(Sandbox):
        def execute_command(self, command: str, env: dict[str, str] | None = None, timeout: float | None = None) -> str:
            raise NotImplementedError

        def list_dir(self, path: str, max_depth: int = 2) -> list[str]:
            raise NotImplementedError

        def glob(self, path: str, pattern: str, *, max_results: int = 200):
            raise NotImplementedError

        def grep(self, path: str, pattern: str, *, glob: str | None = None, literal: bool = False, case_sensitive: bool = False, max_results: int = 100):
            raise NotImplementedError

        def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
            raise NotImplementedError

        def write_file(self, path: str, content: str, append: bool = False) -> None:
            raise NotImplementedError

        def update_file(self, path: str, content: bytes) -> None:
            raise NotImplementedError

        def download_file(self, path: str, *, max_bytes: int | None = None) -> bytes:
            downloaded.append((self.id, path))
            return remote_files[path]

    class _WarmPoolReleaseProvider(SandboxProvider):
        def __init__(self) -> None:
            self._next_id = 0
            self._sandboxes: dict[str, Sandbox] = {}

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            acquired.append(thread_id)
            self._next_id += 1
            sandbox_id = f"remote-turn-{self._next_id}"
            self._sandboxes[sandbox_id] = _TwoTurnRemoteSandbox(sandbox_id)
            return sandbox_id

        def get(self, sandbox_id: str):
            return self._sandboxes.get(sandbox_id)

        def release(self, sandbox_id: str) -> None:
            released.append(sandbox_id)
            self._sandboxes.pop(sandbox_id, None)

    model_inputs: list[list] = []
    fake_model = _make_recording_vision_model(
        [
            AIMessage(content="", tool_calls=[{"name": "view_image", "args": {"image_path": path_one}, "id": "call-view-one"}]),
            AIMessage(content="Image one received."),
            AIMessage(content="", tool_calls=[{"name": "view_image", "args": {"image_path": path_two}, "id": "call-view-two"}]),
            AIMessage(content="Image two received."),
        ],
        model_inputs,
    )
    monkeypatch.setattr("deerflow.client.create_chat_model", lambda **kwargs: fake_model)

    provider = _WarmPoolReleaseProvider()
    set_sandbox_provider(provider)
    try:
        client = DeerFlowClient(
            checkpointer=InMemorySaver(),
            model_name="vision-model",
            thinking_enabled=False,
            system_prompt="You are a vision test assistant.",
            interaction_mode="autonomous",
        )
        answer_one = client.chat("Inspect image one", thread_id="thread-two-turn")
        assert answer_one == "Image one received."
        assert len(model_inputs) == 2
        assert _injected_image_urls(model_inputs[1]) == [_png_data_url(image_one_bytes)]
        assert acquired == ["thread-two-turn"]
        assert released == ["remote-turn-1"]
        assert provider.get("remote-turn-1") is None

        answer_two = client.chat("Inspect image two", thread_id="thread-two-turn")
    finally:
        reset_sandbox_provider()

    assert answer_two == "Image two received."
    assert acquired == ["thread-two-turn", "thread-two-turn"]
    assert released == ["remote-turn-1", "remote-turn-2"]
    assert len(model_inputs) == 4
    turn_two_urls = _injected_image_urls(model_inputs[3])
    assert _png_data_url(image_two_bytes) in turn_two_urls
    assert _png_data_url(image_one_bytes) in turn_two_urls
    all_urls = [url for inputs in model_inputs for url in _injected_image_urls(inputs)]
    assert _png_data_url(host_decoy_bytes) not in all_urls
    assert ("remote-turn-2", path_two) in downloaded
    assert all(sandbox_id == "remote-turn-2" for sandbox_id, _ in downloaded if _ == path_two)
    assert all(path.startswith("/mnt/media/") for _, path in downloaded)


def test_deerflow_client_stream_reports_error_status_for_failed_remote_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed remote custom-mount download surfaces status=error on the stream tool event."""
    from langchain_core.messages import AIMessage

    from deerflow.client import DeerFlowClient
    from deerflow.config.sandbox_config import VolumeMountConfig
    from deerflow.sandbox.sandbox_provider import SandboxProvider, reset_sandbox_provider, set_sandbox_provider

    mounts = [VolumeMountConfig(host_path="/nonexistent/remote-host/media", container_path="/mnt/remote-media", read_only=True)]
    app_config = _make_vision_app_config(mounts)
    _patch_embedded_client_env(tmp_path, monkeypatch, app_config, mounts=[])

    downloads: list[str] = []
    sandbox = _make_stub_remote_sandbox(
        "remote-stream-error-1",
        downloads,
        download_error=OSError("remote download unavailable"),
    )

    class _StubRemoteProvider(SandboxProvider):
        def __init__(self) -> None:
            self.sandbox = sandbox

        def acquire(self, thread_id: str | None = None, *, user_id: str | None = None) -> str:
            return self.sandbox.id

        def get(self, sandbox_id: str):
            return self.sandbox if sandbox_id == self.sandbox.id else None

        def release(self, sandbox_id: str) -> None:
            pass

    model_inputs: list[list] = []
    fake_model = _make_recording_vision_model(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "view_image", "args": {"image_path": "/mnt/remote-media/photo.png"}, "id": "call-view-error"}],
            ),
            AIMessage(content="Could not read the image."),
        ],
        model_inputs,
    )
    monkeypatch.setattr("deerflow.client.create_chat_model", lambda **kwargs: fake_model)

    set_sandbox_provider(_StubRemoteProvider())
    try:
        client = DeerFlowClient(
            model_name="vision-model",
            thinking_enabled=False,
            system_prompt="You are a vision test assistant.",
            interaction_mode="autonomous",
        )
        events = list(client.stream("Inspect /mnt/remote-media/photo.png", thread_id="thread-stream-error"))
    finally:
        reset_sandbox_provider()

    tool_events = [event for event in events if event.type == "messages-tuple" and event.data.get("type") == "tool"]
    assert len(tool_events) == 1
    assert tool_events[0].data["status"] == "error"
    assert "Error reading image file:" in tool_events[0].data["content"]
