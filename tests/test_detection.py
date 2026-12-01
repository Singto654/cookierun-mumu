import cv2
import numpy as np
import pytest

from crbot import coords
from crbot.detection import Detector, stage_names_for
from crbot.settings import TEMPLATE_DIR


@pytest.fixture(scope="module")
def det():
    return Detector()


def test_every_referenced_template_exists(det):
    assert det.load() == []


def _canvas_with(stage):
    """Synthetic 1280x720 frame: the stage template pasted at the top-left of its region."""
    rng = np.random.default_rng(0)
    canvas = rng.integers(0, 40, (720, 1280, 3), dtype=np.uint8)
    tpl = cv2.imread(str(TEMPLATE_DIR / coords.STAGE_TEMPLATES[stage][0]), cv2.IMREAD_COLOR)
    x1, y1, x2, y2 = coords.STAGE_REGIONS[stage]
    h = min(tpl.shape[0], y2 - y1)
    w = min(tpl.shape[1], x2 - x1)
    canvas[y1:y1 + h, x1:x1 + w] = tpl[:h, :w]
    return canvas


@pytest.mark.parametrize("stage", ["MAINMENU", "PURCHASE_ITEM", "GAME_COMPLETE", "ANTI_BOT",
                                   "MYSTERY_BOX", "CONNECTION_LOST", "DAILY_CHECKIN"])
def test_detects_pasted_stage(det, stage):
    assert det.detect_stage(_canvas_with(stage)) == stage


def test_blank_frame_is_unknown(det):
    assert det.detect_stage(np.zeros((720, 1280, 3), np.uint8)) is None


def test_template_files_fit_their_regions(det):
    for stage, files in coords.STAGE_TEMPLATES.items():
        x1, y1, x2, y2 = coords.STAGE_REGIONS[stage]
        for f in files:
            tpl = cv2.imread(str(TEMPLATE_DIR / f), cv2.IMREAD_GRAYSCALE)
            assert tpl.shape[0] <= y2 - y1 and tpl.shape[1] <= x2 - x1, (stage, f, tpl.shape)


def test_group_order_matches_original_bot():
    pre = stage_names_for("PRE_GAME")
    assert pre[:2] == ["CONNECTION_LOST", "INACTIVE"]
    ing = stage_names_for("IN_GAME")
    assert ing == ["GAME_START", "GAME_RELAY", "GAME_COMPLETE", "CONNECTION_LOST", "INACTIVE"]
    assert "RELIC_CLAIM" not in stage_names_for("PRE_GAME", exclude={"RELIC_CLAIM"})
