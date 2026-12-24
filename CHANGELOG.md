# Changelog

## 1.2.0 (2026-12-24)
- The Kinect Face app: one window with your scans (date, head coverage, frames, photos, built or not) and
  New scan, Build (with a progress bar), View, Export for website, Open folder, Delete, Check setup, Update.
- Export for website: a folder with face.glb, the <kinect-face> web component, a working example page and
  instructions. The viewer itself now runs on the same component.
- setup.bat installs Python 3.12 if it's missing, opens the Kinect SDK download if that's missing, and adds a
  Kinect Face shortcut (with its own icon) to the desktop and Start menu.
- Each scan remembers how much of the head it covered.
- tests/run_tests.py: every check in one command; releases only go out when all pass.

## 1.1.1 (2026-12-24)
- "Update available" now shows right after a release (GitHub's raw-file cache could hide it for a few minutes).

## 1.1.0 (2026-12-24)
- No more timer: the scanner tracks your head live and shows a coverage map of your head (ears, face, chin,
  top). Parts turn white once a sharp, steady photo has seen them head-on; red parts are still needed.
- Plain guidance under the map: keep turning, turn back, tilt your head down for the top, and so on.
- Recording stops by itself when the whole head is covered ("SCAN COMPLETE"). R still stops early and tells
  you how much was covered.
- Blurry or fast-moving frames don't count towards coverage.
- Accuracy ideas measured and the ones that made heads worse left out (see "Accuracy: what was tried" in the
  README); 1.5 mm voxels are available with --voxel 0.0015.

## 1.0.0 (2026-12-24)
- Photo texture: the scanner saves a 1080p colour photo every 3rd frame plus the colour camera's factory
  calibration, and build.bat paints your head with the sharpest, most head-on photo for each spot instead of
  the blurry per-point colour (about 2.5x more detail; tested against a 3 mm checker it could not see before).
- Updates from GitHub: the scanner tells you when there's a new version, press U (or run update.bat).
  Your scans, photos and Python setup are never touched; the old version is kept in .update-backup.
- Build is about 2-2.5x faster (head step on its own core, alignments stop once settled).
- Head lined up on its own after the shoulders, so nods don't double the face; small holes filled.
- Scanner checklist: head found, body tracked, nose distance (0.60-0.85 m), READY before recording.
