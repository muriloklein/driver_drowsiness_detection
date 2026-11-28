import cv2
import numpy as np
import pytest

from src.capture import VideoSource
from src.landmarks import DEFAULT_MODEL, FaceLandmarkDetector
from src.preprocessing import Preprocessor

needs_model = pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="rode tools/download_models.py")


def scene(value=120, size=(480, 640)):
    rng = np.random.default_rng(0)
    base = np.full((*size, 3), value, np.uint8)
    return np.clip(base + rng.integers(-10, 10, base.shape), 0, 255).astype(np.uint8)


def write_video(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def test_image_is_read_repeatedly(tmp_path):
    path = tmp_path / "foto.png"
    cv2.imwrite(str(path), scene())
    src = VideoSource(str(path))
    assert src.is_image and not src.is_camera
    for _ in range(3):
        ok, frame = src.read()
        assert ok and frame.shape == (480, 640, 3)


def test_image_in_accented_folder(tmp_path):
    folder = tmp_path / "Área de Trabalho"
    folder.mkdir()
    path = folder / "foto.png"
    ok, buf = cv2.imencode(".png", scene())
    path.write_bytes(buf.tobytes())
    ok, frame = VideoSource(str(path)).read()
    assert ok and frame.shape == (480, 640, 3)


def test_video_yields_every_frame_then_stops(tmp_path):
    path = tmp_path / "video.mp4"
    write_video(path, [scene(60 + 10 * i) for i in range(8)])
    src = VideoSource(str(path))
    assert not src.is_image and not src.is_camera
    assert src.fps == pytest.approx(10, abs=1)
    count = 0
    while src.read()[0]:
        count += 1
    src.release()
    assert count == 8


@pytest.mark.parametrize("name", ["falso.mp4", "falso.png"])
def test_corrupted_file_raises(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"isto nao e um arquivo de midia" * 50)
    with pytest.raises(IOError):
        VideoSource(str(path))


@pytest.mark.parametrize("name", ["nao_existe.mp4", "nao_existe.png"])
def test_missing_file_raises(tmp_path, name):
    with pytest.raises(IOError):
        VideoSource(str(tmp_path / name))


def test_dark_scene_is_brightened_and_flagged():
    pre = Preprocessor()
    dark = scene(25)
    out = pre.process(dark)
    assert pre.last_low_light
    assert out.mean() > dark.mean() * 1.5


def test_bright_scene_is_not_flagged():
    pre = Preprocessor()
    pre.process(scene(150))
    assert not pre.last_low_light


@needs_model
def test_image_without_face_returns_none(tmp_path):
    detector = FaceLandmarkDetector(video_mode=False)
    try:
        assert detector.detect(scene()) is None
    finally:
        detector.close()


@needs_model
def test_video_without_face_runs_to_the_end(tmp_path):
    path = tmp_path / "video.mp4"
    write_video(path, [scene() for _ in range(5)])
    src = VideoSource(str(path))
    detector = FaceLandmarkDetector(video_mode=True)
    try:
        results = []
        while True:
            ok, frame = src.read()
            if not ok:
                break
            results.append(detector.detect(frame))
    finally:
        detector.close()
        src.release()
    assert len(results) == 5 and all(r is None for r in results)
