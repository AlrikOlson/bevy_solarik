---
name: "Bug report"
about: "Something is broken or renders incorrectly."
labels: "bug"
---

## What did you see?

Which object or part of the frame looked wrong? What did you expect to see there? Attach the image if you have it.

<details>
<summary>Example report about a missing reflection</summary>

**1. Attach the failing view.** The outer bulbs are lit, but their reflections disappear inside the old mirror.

![Old mirror crop with a grey patch where deep reflections should be](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/mirror-old.png)

**2. Show what you expected.** From the same pose, the bulbs should recede into the mirror. This corrected frame gives the reviewer a specific place to look.

![The same crop with the reflected bulb row visible](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/mirror-sharp.png)

</details>

## How can we reproduce it?

Include the command, short Bevy snippet or scene and the steps that trigger the problem. If the progressive reference behaves differently, describe the difference.

## Where did it happen?

- Solarik revision and Bevy version
- OS, GPU, driver and graphics backend
- Enabled features, DLSS version if used, and relevant logs
