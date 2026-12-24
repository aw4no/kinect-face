# Kinect Face

Scan your head with a Kinect v2 and get a `face.glb` for your website: your face in normal colour that turns to follow the mouse, and wherever the mouse hovers, a lens with a thin red ring shows the Kinect's white infrared point cloud underneath (like Kinect Studio's 3D view). Scroll breaks it into points.

## What you need

- Kinect v2 + the **Kinect Adapter for Windows** (USB 3.0 + power brick)
- **Kinect for Windows SDK 2.0** (free, from Microsoft). After installing, check that *Kinect Configuration Verifier* goes green.
- 64-bit **Python 3.12** (or 3.10/3.11) from python.org, with "Add to PATH" ticked
- A USB 3 port on an **Intel** (or ASMedia) controller. The desktop is a safer bet than a Ryzen laptop.

## Setup (once)

On this page click **Code → Download ZIP**, unzip it anywhere (e.g. `C:\Apps\kinect-face`), then double-click **setup.bat**. Then run **check.bat**: it tests Python, the packages, the SDK, the Kinect connection and the depth mapping one by one and saves `check-log.txt`. No Kinect plugged in yet? Run **demo.bat**: it fakes a Kinect spin of a test head and builds it, so you know everything is installed.

![the scanner while recording](docs/scanner.png)

## Updating

The scanner checks GitHub when it starts. When there's a new version it says **Update available - press U**: press U, then start scan.bat again. Or double-click **update.bat** any time. Your scans, photos, `.venv` and `viewer\face.glb` are never touched, new Python packages are installed if needed, and the previous version is kept in `.update-backup\`. If an update fails half way, the previous version is put back automatically. What changed is in [CHANGELOG.md](CHANGELOG.md).

## Scan

1. Double-click **scan.bat**. A preview opens: your **head is bright white** (that becomes the model) and your **shoulders are dim** (only used to follow the turn). It uses the Kinect's body tracking to find you, so a desk or your shoulders being closer can't fool it. The right side shows **what it sees**: a colour close-up of your head with the box that becomes the model, and a checklist (head found by body tracking or fallback, body tracked, distance, head pixels). When everything is white it says **READY - press R**; anything red tells you what to fix (e.g. *not tracked - sit back*). While recording, *TRACKING* says whether it's following you (*lost - slow down* if not), and a red **HEAD LOST** bar shows if it can't find your head.
2. Sit on a spinning chair with your **nose 0.60-0.85 m** from the Kinect (the checklist measures to your nose, because the Kinect sees nothing closer than 0.5 m and a nose any nearer gets cut off; about 0.65 m is the sweet spot), Kinect at about head height. Even, soft light on your face.
3. Press **R** and turn slowly (a friend turning the chair is best): ear to ear and back. There's no timer: the scanner tracks your head live and fills in a **coverage map** of your head (ears at the edges, face in the middle, chin at the bottom, top of the head at the top). A part turns **white** once a sharp, steady photo has seen it head-on; **red** parts are still needed, and a red circle shows where the Kinect is looking right now. The line under the map says what to do (*keep turning this way*, *turn back the other way*, *tilt your head down a little* for the top). Frames don't count while you move fast or the photo is blurry. **It stops by itself when the map is all white** and says *SCAN COMPLETE*. You can still press **R** to stop early; it tells you how much was covered and the gaps stay red on the map.
   It records depth (shape), infrared (the white look) and colour (your normal face) together, plus a full 1080p photo every 3rd frame (about 0.4 MB each) for the texture.
4. Press **S** any time for a **snap**: one front photo (`color.png`) + a matching depth map (`depth.png`, near = white) + `mask.png`, saved in `snaps\`. That's for the cheaper "2.5D photo" effect.

## Build the 3D head

Double-click **build.bat** (it takes the newest scan; 2-5 min). You get, in the scan folder:

- `face.glb` - 60k triangles, about 3-4 MB, ready for the web (also copied to `viewer\`), with two looks: a **photo texture** painted from the 1080p photos taken while scanning (`TEXCOORD_0` + an embedded 2048x2048 JPEG), and `_IR` per vertex (infrared brightness; three.js reads it as `geometry.attributes._ir`). Scans made before 1.0.0 have no photos and get the scan's own colour (`COLOR_0`) instead.
- `face_texture.jpg` - the texture on its own
- `face_full.ply` - full detail, for Blender/MeshLab

Then **view.bat** opens the viewer, which is the website effect: **Hover lens** (colour face, infrared points inside the lens), **Infrared** (all points), **Wire**, **Colour**. Move the mouse to turn the head, scroll to scatter. Drop any `.glb` on it.

Options: `build.bat scans\<folder> --tris 40000 --voxel 0.0025 --shoulders --show` (`--shoulders` keeps them in the model)

## How it works

- `kinectface/capture.py` reads the Kinect through the SDK (PyKinect2). Each depth pixel goes through the SDK's own coordinate mapper, so points are in real metres with the lens distortion already removed, and get their colour from the 1080p camera. Only the nearest person (head, neck, top of shoulders) is saved, at 15 fps.
- `kinectface/recon.py` tracks how you turned with multi-scale **coloured ICP** against the model built so far (colour keeps a round head from sliding), fuses every frame into two 2 mm **TSDF** voxel grids (Open3D), one carrying colour and one infrared, extracts the surface, keeps the biggest piece, smooths it a little, decimates it and writes a GLB with both layers in three.js orientation (y up, face looking at +z).
- Tracking follows the camera colour, not infrared: the Kinect lights the scene itself, so a cheek darkens as it turns away, and that changing shading made tracking slip after ~45° in tests.
- `pykinect2/` is the Python 3 / 64-bit fork of Microsoft's PyKinect2 (github.com/tapple/PyKinect2, MIT), bundled so nothing needs patching.

## Accuracy: what was tried

Everything is measured on synthetic Kinect scans with known truth (Kinect-level noise, a wobbly head joint, the head nodding up to 8° on the neck). Baseline: 1.01 mm typical error, 2.80 mm for the worst 5%, 81% of the head within 4 mm.

| idea | result | kept? |
|---|---|---|
| drop all depth-edge pixels | 1.25 mm, 72% covered | no |
| drop only "flying" pixels (depth between both sides) | 1.28 mm; on scans with real flying pixels 1.31 vs 1.06 mm without | no |
| line every frame up again against the finished head | 1.18 mm (1 round), 1.27 mm (2 rounds) | no |
| 1.5 mm voxels instead of 2 mm | 0.91 mm typical but 3.14 mm worst 5% | optional: `--voxel 0.0015` |
| scan until every part is covered by sharp, steady views (1.1.0) | no gaps from rushed or blurry passes, best photos for the texture | yes |

## Photo texture

The depth camera is only 512x424, so colour taken per depth point is about 1.5 mm per pixel and averaged over many frames: mushy. The scanner also saves a full 1080p colour photo 5 times a second, and the colour camera's exact position, lens and angle, taken from the Kinect's own factory calibration. build.bat unwraps the head into a 2048x2048 texture (xatlas) and, for every spot, takes the photo that sees it most head-on, sharpest and while you moved least, checks with that moment's depth that nothing (nose, ear) was in front, evens out each photo's brightness, and only blends photos in a soft band where one hands over to the next. At 0.65 m the colour camera sees about 0.6 mm per pixel. On a synthetic face with a 3 mm checker (finer than the depth camera can see), the old colour lost the checker entirely; the photo texture brings it back, and the colour error drops from 45 to 35 (out of 255).

![truth, old colour, photo texture](docs/texture-test.png)

## Tested

There is no Kinect where this was built, so the pipeline is tested on synthetic Kinect v2 data (`tests/synth.py`): Kinect-like projection with mirrored x and lens distortion, depth noise growing with distance, flying pixels, a wall behind, a head that wobbles and tilts while turning 380°.

| test | frames | median error | 95% error | true surface covered |
|---|---|---|---|---|
| 24 s spin, 1.5 mm noise | 355 of 360 | 0.90 mm | 2.6 mm | 87% |
| 16 s fast spin, 2.5 mm noise | 215 of 240 | 0.91 mm | 2.6 mm | 86% |
| 20 s spin, colour + infrared | 295 of 300 | 0.84 mm | 2.6 mm | 86% |
| ear-to-ear sway, desk closer than you, body tracking | 300 of 300 | 1.00 mm | 2.6 mm | 80%* |
| same, no body tracking (fallback) | 300 of 300 | 1.06 mm | 2.8 mm | 77%* |

| 4 mm noise, 3 cm head-joint jitter (real-Kinect-like) | 300 of 300 | 0.98 mm | 2.4 mm | 81%* |
| same + head nodding/turning up to 8° on the neck | 300 of 300 | 1.04 mm | 3.0 mm | 81%* |

\* the back of the head isn't scanned in an ear-to-ear sway, as intended.

Speed: the head step runs on its own thread right behind the shoulder step, frames are loaded on several cores ahead of time, and each alignment stops as soon as it has settled, so a build is about 2-2.5x faster than before with the same accuracy. (Cutting the scan into chunks and tracking them on all cores at once was tried too: faster still, but joining the chunks cost accuracy, 2.2 mm instead of 1.0 mm, so it isn't used.)

Tracking runs in two stages: head + shoulders follow the chair's turn, then the head alone (chin up) is lined up against the head built so far, so small nods and head turns don't leave a doubled face. Small holes (dark hair, eye sockets) are closed with the colour of their rim.

The uncovered part is mostly the top of the head and under the chin, which the Kinect can't see from the side. Left/right is checked with a one-sided bump: it ends up on the correct side.

What only the real Kinect can tell: the USB link on your PC, and how well tracking holds on real hair (dark hair reflects little infrared, so it can come out patchy; a light-coloured cap or hairspray helps).

## Troubleshooting

- **"No frames after 10 s"**: adapter light off, or USB controller. Try another USB 3 port, then run Kinect Configuration Verifier.
- **Lumpy or doubled face**: you turned too fast or moved your head. Slower, and keep still.
- **Back of the head open**: tracking lost part of the turn (build prints how many degrees it tracked). Do a full turn and a bit more.
