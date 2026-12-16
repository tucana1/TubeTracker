# The Mac's disk image:  dmgbuild -s packaging/dmg_settings.py TubeTracker dist/TubeTracker-Mac.dmg
files = ["dist/TubeTracker.app"]
symlinks = {"Applications": "/Applications"}
icon = "packaging/icon.icns"
background = "packaging/dmg_background.png"
window_rect = ((200, 160), (640, 358))
icon_size = 112
text_size = 13
icon_locations = {"TubeTracker.app": (160, 160), "Applications": (480, 160)}
format = "ULMO"
