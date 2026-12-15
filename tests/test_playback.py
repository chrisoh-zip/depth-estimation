from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import depth_estimation as player


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        ramp = np.linspace(0, 7, 61, dtype=np.float32)[None, :, None]
        self.maps = np.broadcast_to(ramp, (3, 61, 36))

    def test_color_and_orientation(self):
        frame = player.DepthMap(self.maps).frame(0, (180, 320))
        self.assertEqual(frame.shape, (320, 180, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(frame[0, 0, 0], frame[0, 0, 2])  # Far is blue.
        self.assertGreater(frame[-1, 0, 2], frame[-1, 0, 0])  # Near is red.

    def test_constant_depth(self):
        depth = player.DepthMap(np.ones_like(self.maps))
        frame = depth.frame(0, (36, 61))
        self.assertTrue(np.all(frame == depth.colors[0, 0]))

    def test_cache_uses_contents_and_model_size(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder, "a.mov"), Path(folder, "b.mov")
            a.write_bytes(b"clip")
            b.write_bytes(b"clip")
            key = player.cache_path(a, 392)
            self.assertEqual(key, player.cache_path(b, 392))
            self.assertNotEqual(key, player.cache_path(a, 308))
            a.write_bytes(b"another clip")
            self.assertNotEqual(key, player.cache_path(a, 392))

    def playback(self, keys, once=False):
        with (patch.object(player, "get_key", side_effect=keys),
              patch.object(player.time, "monotonic", return_value=0),
              patch.object(player.DepthMap, "frame") as frame,
              patch.object(cv2, "imshow")):
            player.play(self.maps, 24, (36, 61), once)
            return [call.args[0] for call in frame.call_args_list]

    def test_pause_resume_restart_quit(self):
        self.assertEqual(self.playback([255, 32, 255, 32, ord("r"), 27]), [0, 1, 2, 0])

    def test_once_and_loop(self):
        self.assertEqual(self.playback([255] * 3, once=True), [0, 1, 2])
        self.assertEqual(self.playback([255] * 3 + [27]), [0, 1, 2, 0])

    def test_exit_keys_and_close_button(self):
        for key, visible in [(ord("q"), 1), (ord("Q"), 1), (27, 1), (-1, 0)]:
            with patch("cv2.waitKey", return_value=key), patch("cv2.getWindowProperty", return_value=visible):
                self.assertEqual(player.get_key(1), 27)
