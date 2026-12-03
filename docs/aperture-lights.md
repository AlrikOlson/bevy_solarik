# Measure the light under a lantern

If pavement looks too dark, try a single lamp before changing the lighting in a whole street. The Bistro test used an open-bottom lantern above a grey floor so the light, exposure and measurement area were all known.

## Isolated lantern

Place an 800 lm point light 2 m above a grey floor. Surround it with five opaque, light-absorbing panels forming a 0.4 m box. Leave the bottom open and turn off sky, sun and moon. The separate measurement rig can generate that exact setup.

```sh
python tools/make_lightbox.py --lantern
```

At 640 × 360 and EV100 2, the reference accumulated 4,096 warm-up frames and realtime accumulated 2,048. Rectangles are `x, y, width, height` in pixels from the upper-left corner. RR means DLSS Ray Reconstruction.

| Floor patch | Rectangle | Reference nits | RR difference | Raw difference |
|---|---|---:|---:|---:|
| Centre | 280,160,80,40 | 2.2916 | −0.02 EV | −0.00 EV |
| Left | 170,210,60,40 | 1.2968 | −0.01 EV | −0.02 EV |
| Right | 410,210,60,40 | 1.2970 | −0.03 EV | −0.01 EV |

The floor just below the lantern measured 2.2916 cd/m² in the reference. All three realtime patches were within 0.03 stops. The target in this fixture was 0.25 stops.

**1. Find the opening.** The dim backdrop outlines the sides and top of the housing. Find the opening along its lower edge.

![The open-bottom lantern housing hangs above the patch of light it casts on the floor](images/guides/lantern-housing.png)

**2. Measure the floor.** The backdrop is removed for this view. The 800 lm point and its housing stay 2 m above the grey floor. The September measurements above used their own camera.

![A square footprint on the grey floor has a bright middle and softer edges](images/guides/lantern-floor.png)

## Bistro

The historical Bistro comparison reported a 0.6–1.2-stop deficit without recording exact rectangles. The September 6, 2026 rerun used these explicit regions at frame 400. It held the camera and lighting fixed and raised the exposure setting to EV100 8 to avoid clipping the sampled pavement.

| Pavement patch | Rectangle | Reference nits | RR difference | Raw difference |
|---|---|---:|---:|---:|
| Left of post | 258,443,20,30 | 4.6022 | +0.16 EV | −0.35 EV |
| Railing shadows | 340,502,25,20 | 1.1240 | +0.06 EV | −0.28 EV |
| Post contact shadow | 282,491,16,20 | 0.3645 | −0.19 EV | +0.33 EV |

The reference had 16,384 warm-up frames at 960 × 540. The three final regions were within half a stop. The railing reference changed by 0.20 stops from 8,192 to 16,384 frames, enough to matter when judging small differences.

## Reproduction and interpretation

In the historical Bistro rig, use `SCENE_LINEAR=1`, `NR_START=400`, `NR_RES=960x540`, `NR_CAPTURE=1` and `SCENE_NIGHT_EV=8`. Capture each renderer to its own directory. Use 2,048 warm-up frames for realtime and 16,384 for the reference.

```sh
python tools/photometry.py --ev100 8 --patch railing=340,502,25,20 \
  reference=reference.png rr=rr.png raw=raw.png
```

Replace the three filenames with your captures. The run used Solarik `bb4104d`, rig `6eb7fcf` and an RTX 4090 on Vulkan. The measured regions describe brightness. Motion stability and noise need a sequence and independent samples. [Capture a scene from this checkout](reference-capture.md).
