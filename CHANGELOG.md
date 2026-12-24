# Changelog

## 1.0.0 (2026-12-24)
- Photo texture: the scanner saves a 1080p colour photo every 3rd frame plus the colour camera's factory
  calibration, and build.bat paints your head with the sharpest, most head-on photo for each spot instead of
  the blurry per-point colour (about 2.5x more detail; tested against a 3 mm checker it could not see before).
- Updates from GitHub: the scanner tells you when there's a new version, press U (or run update.bat).
  Your scans, photos and Python setup are never touched; the old version is kept in .update-backup.
- Build is about 2-2.5x faster (head step on its own core, alignments stop once settled).
- Head lined up on its own after the shoulders, so nods don't double the face; small holes filled.
- Scanner checklist: head found, body tracked, nose distance (0.60-0.85 m), READY before recording.
