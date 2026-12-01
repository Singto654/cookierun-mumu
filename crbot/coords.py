"""Screen layout in the canonical 1280x720 space (from cookierun-classic-bot/config.py).

Buttons are (x, y) centres. Each tap is scattered inside a +/- box around the centre by
crbot.humanize — the box defaults to humanize.tap_half_px (15 px, the same envelope the
original bot proved with its +/-15 px jitter). A 4-tuple (x, y, half_w, half_h) overrides
the box for one button.
"""
CANON_W, CANON_H = 1280, 720

MATCH_THRESHOLD = 0.8

# ---------------------------------------------------------------- stage templates
STAGE_TEMPLATES = {
    # higher priority stages first (order matters for a full scan)
    "GAME_START":              ["GAME_START_1.png"],
    "GAME_RELAY":              ["GAME_RELAY_1.png"],
    "ANTI_BOT":                ["ANTI_BOT_1.png"],
    "CONNECTION_LOST":         ["CONNECTION_LOST_1.png", "CONNECTION_LOST_2.png"],
    "INACTIVE":                ["INACTIVE_1.png"],
    "GAME_COMPLETE":           ["GAME_COMPLETE_1.png"],
    "OVERTAKE_BREAK_SCORE":    ["OVERTAKE_BREAK_SCORE_1.png"],
    "MYSTERY_BOX":             ["MYSTERY_BOX_1.png"],
    "CONGRATULATIONS":         ["CONGRATULATIONS_1.png", "CONGRATULATIONS_2.png"],
    "RELIC_COMPLETE":          ["RELIC_COMPLETE_1.png"],
    "RELIC_CLAIM":             ["RELIC_CLAIM_1.png"],
    "TOO_MANY_TREASURES":      ["TOO_MANY_TREASURES_1.png"],
    "PICK_BOOSTS":             ["PICK_BOOSTS_1.png"],   # cut from a live MuMu screen
    "REVIEW":                  ["REVIEW_1.png"],        # "Are you having fun? ... review!" (live)
    "MAINMENU":                ["MAINMENU_1.png"],
    "PARTY_RUN":               ["PARTY_RUN_1.png"],
    "GAME_SETTINGS":           ["GAME_SETTINGS_1.png"],
    "PURCHASE_ITEM":           ["PURCHASE_ITEM_1.png"],
    "LEVEL_UP":                ["LEVEL_UP_1.png"],
    "DAILY_CHECKIN":           ["DAILY_CHECKIN_1.png"],
    "DAILY_CHECKIN_BOOST_SET": ["DAILY_CHECKIN_BOOST_SET_1.png"],
    "DAILY_TREASURE":          ["DAILY_TREASURE_1.png"],
    "DAILY_NEW":               ["DAILY_NEW_1.png"],
    "ENTER_LEAGUE":            ["ENTER_LEAGUE_1.png"],
    "LEAGUE_RESULTS":          ["LEAGUE_RESULTS_1.png"],
    "PREVIOUS_RANK_RESULTS":   ["PREVIOUS_RANK_RESULTS_1.png"],
}

# (x1, y1, x2, y2) search windows — restricting the match keeps detection fast.
STAGE_REGIONS = {
    "MAINMENU":                (154, 150, 344, 225),
    "PARTY_RUN":               (359, 44, 922, 138),
    "GAME_SETTINGS":           (484, 62, 769, 122),
    "PURCHASE_ITEM":           (474, 84, 602, 138),
    "GAME_START":              (573, 265, 733, 427),
    "GAME_RELAY":              (573, 265, 733, 427),
    "GAME_COMPLETE":           (523, 27, 757, 116),
    "OVERTAKE_BREAK_SCORE":    (479, 64, 799, 132),
    "MYSTERY_BOX":             (503, 46, 782, 107),
    "CONGRATULATIONS":         (372, 85, 909, 200),
    "LEVEL_UP":                (481, 34, 798, 130),
    "RELIC_COMPLETE":          (480, 63, 578, 106),
    "RELIC_CLAIM":             (412, 72, 865, 191),
    "DAILY_CHECKIN":           (491, 21, 792, 75),
    "DAILY_CHECKIN_BOOST_SET": (523, 88, 754, 182),
    "DAILY_TREASURE":          (452, 117, 824, 161),
    "DAILY_NEW":               (432, 12, 849, 78),
    "ENTER_LEAGUE":            (318, 235, 962, 384),
    "LEAGUE_RESULTS":          (512, 52, 779, 105),
    "ANTI_BOT":                (309, 10, 968, 111),
    "CONNECTION_LOST":         (351, 203, 936, 405),
    "INACTIVE":                (358, 247, 934, 372),
    "PREVIOUS_RANK_RESULTS":   (454, 42, 832, 115),
    # original (353, 154, 931, 476) was 2x4 px SMALLER than its 580x326 template, so the
    # stage could never be detected; grown just enough to contain it.
    "TOO_MANY_TREASURES":      (350, 151, 934, 481),
    "PICK_BOOSTS":             (400, 90, 880, 155),
    "REVIEW":                  (400, 240, 880, 370),
}

# ---------------------------------------------------------------- detection groups
DETECTION_ALWAYS_STAGES = ("CONNECTION_LOST", "INACTIVE")

DETECTION_GROUPS = {
    "PRE_GAME": (
        "CONGRATULATIONS", "LEVEL_UP", "RELIC_COMPLETE", "RELIC_CLAIM",
        "DAILY_CHECKIN", "DAILY_CHECKIN_BOOST_SET", "DAILY_TREASURE", "DAILY_NEW",
        "ENTER_LEAGUE", "LEAGUE_RESULTS", "PREVIOUS_RANK_RESULTS", "TOO_MANY_TREASURES",
        "PARTY_RUN", "GAME_SETTINGS", "PICK_BOOSTS", "REVIEW", "MAINMENU", "PURCHASE_ITEM",
    ),
    "IN_GAME": ("GAME_START", "GAME_RELAY", "GAME_COMPLETE"),
    # The original POST_GAME group lacked the popups that actually follow a run (Level Up,
    # Congratulations reward, relic, league...): the user's video shows Level Up waiting 31 s
    # for the old 30 s full-scan fallback. MAINMENU stays last.
    "POST_GAME": (
        "ANTI_BOT", "OVERTAKE_BREAK_SCORE", "MYSTERY_BOX", "LEVEL_UP", "CONGRATULATIONS",
        "RELIC_COMPLETE", "RELIC_CLAIM", "LEAGUE_RESULTS", "PREVIOUS_RANK_RESULTS",
        "ENTER_LEAGUE", "TOO_MANY_TREASURES", "DAILY_CHECKIN", "DAILY_TREASURE",
        "DAILY_NEW", "REVIEW", "MAINMENU",
    ),
}

# seconds without a grouped hit before a full-template scan. Was 60 / 300 / 30 s when every
# capture cost ~0.4 s of adb; with MuMu IPC capture a full scan is cheap, so scan often.
DETECTION_RECOVERY_SCAN_INTERVAL = {"PRE_GAME": 3.0, "IN_GAME": 10.0, "POST_GAME": 3.0}

# ---------------------------------------------------------------- helper templates
FRIEND_TOP_LEADERBOARD_TEMPLATE = ["FRIEND_TOP_LEADERBOARD_1.png"]
FRIEND_BOTTOM_LEADERBOARD_TEMPLATE = ["FRIEND_BOTTOM_LEADERBOARD_1.png"]
FRIEND_SEND_LIFE_TEMPLATE = ["FRIEND_SEND_LIFE_1.png"]
NO_LIVES_TO_RECEIVE_TEMPLATE = ["NO_LIVES_TO_RECEIVE_1.png"]
ALL_LIVES_RECEIVED_AND_SENT_TEMPLATE = ["ALL_LIVES_RECEIVED_AND_SENT_1.png"]
CONFIRM_SEND_LIFE_TEMPLATE = ["CONFIRM_SEND_LIFE_1.png"]

# original (701, 505, 1091, 578) clipped the 372 px result banner, which sits at x 730-1102
# on MuMu (measured on the user's screenshot) -> Multi-Buy success was never seen and every
# round waited the full 30 s timeout. Grown with margin on all sides.
RANDOM_BOOST_REGION = (690, 495, 1130, 590)
FRIEND_TOP_LEADERBOARD_REGION = (149, 272, 203, 574)
FRIEND_BOTTOM_LEADERBOARD_REGION = (272, 545, 610, 625)
FRIEND_SEND_LIFE_REGION = (608, 274, 721, 630)
NO_LIVES_TO_RECEIVE_REGION = (454, 223, 824, 575)
ALL_LIVES_RECEIVED_AND_SENT_REGION = (396, 267, 882, 346)
CONFIRM_SEND_LIFE_REGION = (640, 402, 944, 515)

# "Any": buy ONE Random Boost and keep whatever it gives (cookierun-classic-bot
# purchase_random_boost — defined there but never wired into its loop).
ANY_BOOST = "Any"

# Desired Random Boost choices (name -> template). Must match the in-game Multi-Buy target.
BOOSTS = {
    "Double Coins":           ["BOOST_DOUBLE_COINS_1.png"],
    "+15% Score Bonus":       ["BOOST_15P_SCORE_BONUS_1.png"],
    "-15% HP Drain":          ["BOOST_M15P_HP_DRAIN_1.png"],
    "Revive Once with 80 HP": ["BOOST_REVIVE_ONCE_WITH_80HP_1.png"],
    "70% Crush Chance":       ["BOOST_70P_CRUSH_CHANCE_1.png"],
    "+17% Base Speed":        ["BOOST_17P_BASE_SPEED_1.png"],
    "Gold Coin Magic":        ["BOOST_GOLD_COIN_MAGIC_1.png"],
    "-30% Collision Damage":  ["BOOST_M30P_COLLISION_DAMAGE_1.png"],
    "+20% HP from Potions":   ["BOOST_20P_HP_FROM_POTIONS_1.png"],
    "Magnetic Aura":          ["BOOST_MAGNETIC_AURA_1.png"],
    "2 Pit Lifts":            ["BOOST_2PIT_LIFTS_1.png"],
}

# "Pick desired Boosts!" dialog (opened by MULTI_PURCHASE_BUTTON). Measured on a live MuMu
# 1280x720 screen: radio centres, row-major, in the same order as BOOSTS. Multi-Buy stays
# grey (disabled) until at least one radio is selected. Empty radio scores ~1.0 against
# BOOST_RADIO_EMPTY, a selected one ~0.74; Multi-Buy mean saturation 0.2 grey vs 137 enabled.
_RADIO_X = (284, 666)
_RADIO_Y = (175, 224, 274, 323, 373, 422)
BOOST_RADIOS = {name: (_RADIO_X[i % 2], _RADIO_Y[i // 2]) for i, name in enumerate(BOOSTS)}
BOOST_RADIO_EMPTY_TEMPLATE = ["BOOST_RADIO_EMPTY_1.png"]
BOOST_RADIO_EMPTY_MIN = 0.90
BOOST_RADIO_HALF = 8                      # tap inside the 31 px radio
MULTI_BUY_BOX = (545, 565, 725, 612)      # x1, y1, x2, y2 for the enabled/disabled check

# "Buy some Boosts!" top row on the PURCHASE_ITEM screen (x, y, w, h), measured on a live
# MuMu 1280x720 screen. A ticked tile turns yellow with a green check: yellow-pixel share
# measured 0.64-0.72 ticked vs 0.02-0.07 unticked. Tapping the tile toggles it
# (cookierun-classic farm_boosts taps the tile and re-checks).
BOOST_TILES = {
    "hp_potion":    (157, 368, 142, 142),
    "pocket_watch": (310, 368, 142, 142),
    "double_xp":    (463, 368, 142, 142),
}
BOOST_TILE_LABELS = {"hp_potion": "HP Potion", "pocket_watch": "นาฬิกาพก (800)",
                     "double_xp": "Double XP x2 (800)"}
BOOST_TILE_CHECKED_MIN_YELLOW = 0.30
BOOST_TILE_TAP_HALF = 30

# Bottom row of the same panel. A tile with stock shows a count badge (top-right); an
# empty one shows a price tag with a silver coin (bottom-left). Coin template (15x15, cut
# from a live price tag) scores 0.865-1.00 on price tags vs <= 0.33 on stocked tiles.
ITEM_TILES = {
    "fast_start":   (157, 527, 142, 142),
    "cookie_relay": (310, 527, 142, 142),
    "random_boost": (463, 527, 142, 142),
}
PRICE_COIN_TEMPLATE = ["PRICE_COIN_1.png"]
PRICE_COIN_MIN = 0.65

# Prices seen in the user's 2026-12-01 video (the game may change them).
PRICES = {"fast_start": 1600, "cookie_relay": 3000, "random_boost": 1200,
          "random_boost_reroll": 600, "pocket_watch": 800, "double_xp": 800, "hp_potion": 800}
MULTI_BUY_MIN_SATURATION = 50.0
PICK_BOOSTS_CLOSE_BUTTON = (1042, 81, 12, 12)

HELPER_TEMPLATES = (
    FRIEND_TOP_LEADERBOARD_TEMPLATE, FRIEND_BOTTOM_LEADERBOARD_TEMPLATE,
    FRIEND_SEND_LIFE_TEMPLATE, NO_LIVES_TO_RECEIVE_TEMPLATE,
    ALL_LIVES_RECEIVED_AND_SENT_TEMPLATE, CONFIRM_SEND_LIFE_TEMPLATE,
    BOOST_RADIO_EMPTY_TEMPLATE, ["PRICE_COIN_1.png"],
)

# ---------------------------------------------------------------- buttons (x, y[, half_w, half_h])
START_BUTTON = (955, 650)
PLAY_BUTTON = (895, 620)
FAST_START_ITEM = (235, 600)
COOKIE_RELAY_ITEM = (385, 600)
RANDOM_BOOST_ITEM = (535, 600)
PURCHASE_BUTTON = (925, 295)
MULTI_PURCHASE_BUTTON = (1100, 195)
MULTI_BUY_BUTTON = (640, 587)
FAST_START_USE_BUTTON = (655, 340)
COOKIE_RELAY_USE_BUTTON = (655, 340)
COMPLETE_FINISH_BUTTON = (460, 625)
ACCEPT_MYSTERY_BOX_BUTTON = (650, 645)
ACCEPT_CONGRATULATIONS_BUTTON = (640, 565)
ACCEPT_LEVEL_UP_BUTTON = (640, 640)
ACCEPT_DAILY_CHECKIN_BUTTON = (640, 660)
ACCEPT_DAILY_CHECKIN_BOOST_SET_BUTTON = (640, 568)
ACCEPT_DAILY_TREASURE_BUTTON = (650, 570)
ACCEPT_DAILY_NEW_BUTTON = (1128, 74)
ACCEPT_ENTER_LEAGUE_BUTTON = (640, 460)
ACCEPT_LEAGUE_RESULTS_BUTTON = (640, 610)
ACCEPT_PREVIOUS_RANK_RESULTS_BUTTON = (640, 615)
ACCEPT_TOO_MANY_TREASURES_BUTTON = (640, 545)
ACCEPT_OVERTAKE_BREAK_SCORE_BUTTON = (465, 640)
RELIC_COMPLETE_BUTTON = (530, 110)
RELIC_CLAIM_BUTTON = (640, 580)
RELIC_CLOSE_BUTTON = (1076, 154)
CONNECTION_LOST_RELOAD_BUTTON = (640, 460)
INACTIVE_RELOAD_BUTTON = (640, 460)
MAIL_BOX_BUTTON = (686, 677)
MAIL_BOX_LIVES_TAB_BUTTON = (630, 148)
MAIL_BOX_CLOSE_BUTTON = (1130, 87)
QUICK_RECEIVE_AND_SEND_LIVES_BUTTON = (652, 612)
ACCEPT_ALL_LIVES_RECEIVED_AND_SENT_BUTTON = (640, 462)
CONFIRM_SEND_LIFE_BUTTON = (797, 460)
CLOSE_SEND_LIFE_DIALOG_BUTTON = (645, 463)
LEADERBOARD_TOP_POSITION = (435, 260)
LEADERBOARD_BOTTOM_POSITION = (435, 620)
CLOSE_ANNOUNCEMENT_DIALOG_BUTTON = (1127, 66)
EXIT_PARTY_RUN_MODE_BUTTON = (1214, 89)
EXIT_GAME_SETTINGS_BUTTON = (1116, 98)
# Review prompt: always CANCEL (Confirm opens the store and leaves the game). Verified live:
# template score 1.00 before, 0.10 after tapping here.
REVIEW_CANCEL_BUTTON = (487, 462, 60, 22)

# ---------------------------------------------------------------- "Find the jumping card"
# (x, y, w, h) of the 6 cards, row-major (cookierun-classic-bot ANTI_BOT_CARD_POS_1..6).
_CARD_W, _CARD_H = 183, 241
CARD_BOXES = [
    (346, 179, _CARD_W, _CARD_H), (542, 179, _CARD_W, _CARD_H), (738, 179, _CARD_W, _CARD_H),
    (346, 435, _CARD_W, _CARD_H), (542, 435, _CARD_W, _CARD_H), (738, 435, _CARD_W, _CARD_H),
]
CARD_TAP_MARGIN = 20      # keep taps this far inside each card edge
