---
name: "Feature request"
about: "Suggest a change or describe something you need."
labels: "enhancement"
---

## What are you building?

Describe a scene and what you want the player to see or do.

## What gets in the way?

Show the current setup or workaround. A short code sample or a picture can help.

<details>
<summary>Example request about small lights in a mirror</summary>

**1. Show the current obstacle.** With fixed sampling, a narrow reflected bulb can fall between pixels. Look along the row nearest the mirror centre.

![The dressing-room bulb row with fixed pixel sampling](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/coverage-fixed.png)

**2. Describe a visible success condition.** Here four samples per pixel keep more of the row visible under the same lighting budget. A request could use this crop to explain the desired result.

![The same mirror crop with the bulbs more evenly represented](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/99e8b48ffbc3f2b0d8059151735c277bc9c71b6b/docs/images/guides/coverage-spatial.png)

</details>

## What would count as working?

Describe the visible result or the operation you want to be able to perform.
