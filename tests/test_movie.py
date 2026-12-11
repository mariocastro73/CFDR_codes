import numpy as np
from PIL import Image

from cfdr import movie


def test_clean_clips_steps():
    assert movie.clean(np.array([3, 5, 5, 2, 2])).tolist() == [3, 4, 5, 4, 3]


def test_two_parallel_dashed_bonds(tmp_path):
    a = np.zeros((200, 300, 3), np.uint8)
    for y in (60, 80):  # two horizontal dashed lines 20 px apart
        for x0 in range(20, 260, 16):
            a[y - 1:y + 2, x0:x0 + 8] = (255, 255, 0)
    p = tmp_path / "f.png"
    Image.fromarray(a).save(p)
    g, _ = movie.links(str(p))
    assert len(g) == 2
