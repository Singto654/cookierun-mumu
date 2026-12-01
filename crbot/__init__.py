"""CookieRun Classic bot for MuMuPlayer.

Merged from two projects:
  * cookierun-classic-bot  -> stage/template flow, daily/league/relic/lives handlers, templates
  * cookierun-classic      -> crash containment, lost-tap recovery, in-run jump/slide AI,
                              fast window capture, metrics, GUI controller, card-screen stand-down
New in the merge: every tap lands on a fresh point and every pause has a fresh length
(see crbot/humanize.py), plus MuMuPlayer adb auto-discovery (crbot/mumu.py).
"""
__version__ = "1.0.0"
