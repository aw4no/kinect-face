# Kinect Face

<img src="docs/icon.png" width="72" align="right">

Scan your head with a Kinect v2 and put it on your website: your face in colour, turning to follow the mouse, and wherever the mouse hovers, a lens with a thin red ring shows the Kinect's white infrared point cloud underneath. Scrolling breaks it into points.

## What you need

- Kinect v2 + the **Kinect Adapter for Windows** (USB 3.0 + power brick)
- A Windows PC with a USB 3 port on an **Intel** (or ASMedia) controller. A desktop is a safer bet than a Ryzen laptop.
- The **Kinect for Windows SDK 2.0** (free; setup opens the download page if it's missing)
- Python is installed for you by setup if you don't have it.

## Install (once)

1. On this page click **Code → Download ZIP** and unzip it anywhere, e.g. `C:\Apps\kinect-face`.
2. Double-click **setup.bat**. It installs Python 3.12 if needed (with winget), checks for the Kinect SDK, installs everything into a private `.venv` folder, and adds a **Kinect Face** shortcut to your desktop and Start menu.
3. Open **Kinect Face** and click **Check setup**: it tests Python, the packages, the SDK, the Kinect, the depth mapping and body tracking one by one.

No Kinect plugged in yet? **demo.bat** fakes a Kinect scan of a test head and builds it, so you can try everything.

## Using it

![the Kinect Face app](docs/app.png)

![the scanner while recording](docs/scanner.png)

1. **New scan** opens the scanner. Your head shows bright white (that becomes the model), your shoulders dim (only used to follow the turn). Sit with your **nose 0.60-0.85 m** from the Kinect (about 0.65 m is best; any closer and the Kinect can't see your nose), Kinect at head height, soft even light. When the checklist is all white it says **READY - press R**.
2. Press **R** and turn slowly, ideally on a spinning chair turned by a friend: ear to ear and back. The **coverage map** fills in as you go: ears at the edges, face in the middle, chin at the bottom, top of the head at the top. A part turns **white** once a sharp, steady photo has seen it head-on; **red** is still needed; the red circle is where the Kinect is looking now. Follow the line under the map (*keep turning this way*, *turn back the other way*, *tilt your head down a little*). **It stops by itself when the map is all white.** R stops early; the gaps stay red.
3. Back in the app, pick the scan and click **Build** (a minute or two; a progress bar shows how far it is). It opens in your browser when done.
4. **View** shows it again any time: hover the face for the infrared lens, scroll to scatter, buttons for infrared, wireframe and colour.
5. **Export for website** makes a folder with `face.glb`, `kinect-face.js`, a working example page and HOW-TO-USE.txt.

## On your website

```html
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
</script>
<script type="module" src="kinect-face.js"></script>

<kinect-face src="face.glb" scatter="scroll" style="display:block;height:100vh"></kinect-face>
```

Attributes: `mode` = `hover` (default) | `points` | `wire` | `colour`; `scatter` = `0`..`1` or `scroll`; `follow` = `window` (the head follows the mouse anywhere on the page, default) | `element`; `lens` = lens size (default `0.17`). Events: `load`, `error`. It pauses while off screen and respects reduced-motion settings.

## Updating

The app and the scanner check GitHub when they start. When there's a new version the app shows **Update** (or press **U** in the scanner, or run **update.bat**). Your scans, photos, exports and `.venv` are never touched, new packages are installed if needed, the previous version is kept in `.update-backup\`, and if an update fails half way the previous version is put back. What changed: [CHANGELOG.md](CHANGELOG.md).

## What a build makes

In the scan's folder: `face.glb` (60k triangles, 3-4 MB: a **photo texture** painted from the 1080p photos plus `_IR`, infrared brightness per vertex), `face_texture.jpg`, and `face_full.ply` (full detail, for Blender/MeshLab). Scans made before 1.0.0 have no photos and get the scan's own colour instead.

Command line (power users): `build.bat scans\<folder> --tris 40000 --voxel 0.0015 --shoulders --show`; `scan.bat`, `view.bat`, `check.bat` and `snap.bat` (one front photo + depth map, for a cheaper 2.5D effect) still work.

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
| black hair (70% of hair depth missing): fill with a smooth closed surface, trim with the room depth seen behind the head, smooth the hair only (1.3.0) | hair within 4 mm: 74% -> 96% | yes |
| move each photo to the moment it was really taken (colour camera delay, estimated per scan) | found the delay (30 ms for a true 33 ms), texture not measurably better | no |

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

## For developers

`python tests/run_tests.py` runs every check on synthetic Kinect scans with known truth (build accuracy, texture, old scans, live tracking and coverage, the scanner program against a fake Kinect, the updater) and fails if a change makes heads worse. Releases only go out when it passes (13 of 13 for 1.2.0).

## Troubleshooting

- **"No frames after 10 s"**: adapter light off, or USB controller. Try another USB 3 port, then run Kinect Configuration Verifier.
- **Lumpy or doubled face**: you turned too fast or moved your head on your neck. Turn the chair, not your neck, and follow the map.
- **Nose missing**: you were closer than 0.5 m; wait for NOSE DISTANCE to be white.
- **Map won't finish the top**: tilt your head down a little while turned to each side, as the guidance says.
- **Patchy hair**: dark hair reflects little infrared. Since 1.3.0 the build fills and trims it (rescan once after updating so the scan has the room depth it needs). Still lumpy? A light-coloured cap or a little dry shampoo/hairspray helps.
- **Blurry texture**: light your face from the front (the checklist's LIGHT line turns red when the room is too dark: the colour camera then halves its frame rate and every photo smears), and pause for a moment at each angle (SPEED line).
