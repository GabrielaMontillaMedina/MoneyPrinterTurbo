from types import SimpleNamespace
from unittest.mock import patch
import pytest
from app.models.schema import VideoParams, VideoConcatMode
from app.services import video


class SourceClip:
    size = (1080, 1920)
    w, h = size
    duration = 3.0

    def subclipped(self, start, end):
        child = SourceClip()
        child.duration = end - start
        return child

    def close(self):
        pass


@pytest.mark.parametrize(
    "mode",
    [
        VideoParams(video_subject="Coffee").video_concat_mode,
        "sequential",
        None,
        VideoConcatMode.random,
    ],
)
def test_combine_accepts_request_model_default_and_supported_modes(tmp_path, mode):
    audio = SimpleNamespace(duration=2.0, close=lambda: None)
    with (
        patch.object(video, "AudioFileClip", return_value=audio),
        patch.object(
            video,
            "_open_video_clip_quietly",
            side_effect=lambda *args, **kwargs: SourceClip(),
        ),
        patch.object(video, "_write_videofile_with_codec_fallback") as writer,
        patch.object(video, "concat_video_clips_with_ffmpeg") as concat,
        patch.object(video, "delete_files"),
    ):
        output = str(tmp_path / "combined.mp4")
        assert (
            video.combine_videos(
                output, ["source.mp4"], "audio.mp3", video_concat_mode=mode
            )
            == output
        )
    writer.assert_called_once()
    concat.assert_called_once()


