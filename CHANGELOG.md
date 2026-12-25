# Changelog

## 1.3.2 (2026-12-25)
- View always opens the build you just made (the browser could show an older copy of face.glb).
- Every build saves build-log.txt in its scan folder.
- The coverage map is stricter: a view now counts for surface within 45 deg of it (was 55), so a short turn
  (about 135 deg) can't finish a scan any more. Turn further to each side and tilt down for the top of the head.
- Tests: fake scans can now have rough black hair (--hairnoise, --hairspike).

## 1.3.1 (2026-12-25)
- More accurate head shape: the filled-in surface from 1.3.0 is now put back onto the measured surface
  wherever there is one, so only real gaps are made up. Hair scan: worst 5% 7.2 -> 6.7 mm, hair within 4 mm
  96.5% -> 97.4%. Normal scan: worst 5% 3.27 -> 3.19 mm.
- Tried and left out: 1.5 mm voxels with the new fill (1.13 mm typical, 3.49 mm worst 5%: worse).

## 1.3.0 (2026-12-25)
- Black hair: the Kinect gets little or no depth from dark hair, so the head had holes and a lumpy top. The
  build now fills the missing hair with a smooth closed surface, trims it back wherever the Kinect saw the room
  behind your head (so it can't come out bigger than you), and smooths the hair (never the face). On a fake
  scan with 70% of hair pixels missing: hair coverage 74% -> 96%. **Rescan once**: the scanner now also saves
  each frame's room depth, which the trimming needs (older scans get the fill without the trim).
- Sharper photos: the scanner now also takes a photo on every frame while your head is nearly still (not only
  every 3rd frame), and only steady moments count towards the coverage map (under 18 deg/s, was 25).
- New checklist lines: LIGHT (the colour camera halves its frame rate in a dim room and every photo smears:
  light your face) and SPEED (too fast: pause at each angle). Guidance says "turn a little, then pause".
- Tried and left out: estimating the colour camera's delay behind the depth camera and moving each photo to
  that moment. It found the delay but didn't make the texture measurably better.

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
