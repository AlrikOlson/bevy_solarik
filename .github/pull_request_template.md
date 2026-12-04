## What changed in the scene or workflow?

Describe the result and link the issue if there is one.

## How can a reviewer see it?

Give the command or steps. For a visual change, attach matched frames with the same camera, size and exposure. For a documentation change, show the step a reader can now complete.

<details>
<summary>Example of a matched visual review</summary>

**1. Capture the starting material.** Use the bars behind the clear window to compare the inside and outside of the frame.

![A clear window in front of neutral vertical bars](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/glass-clear.png)

**2. Capture your edit from the same spot.** The tinted face changes the colour inside the window. The unaffected area outside gives the reviewer a control in both images.

![The same window now blue while the bars outside retain their colour](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/glass-tint.png)

</details>

## What did you verify?

For a renderer feature, name the part of the engine that owns it and the other scene that can reuse it. Give the GPU, driver, output size and whole-frame cost of the moving comparison. Include slow frames, visible regressions and any configurations still awaiting a result. [Project comparison guide](../CONTRIBUTING.md#choosing-renderer-work).
