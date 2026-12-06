"""Measure rectangles of one scene of a benchmark survey capture.

`SOLARIK_BENCHMARK_CAPTURE=DIRECTORY` makes the `survey` test write, per scene,
`{scene}-reference.exr`, `{scene}-realtime.exr` (the mean of the measured
realtime frames) and `{scene}-deviation.exr` (red: each pixel's standard
deviation of luminance over those frames; green: its mean luminance).

For each rectangle `name:x0:y0:x1:y1`, in pixels from the top left with x1 and
y1 excluded, this script prints:

- brightness: the mean luminance of the realtime image divided by the
  reference's;
- deviation: the summed standard deviation divided by the summed mean
  luminance;
- detail: the slope k of the least-squares fit d_realtime = k * d_reference.
  d holds the differences between horizontally and vertically adjacent means
  of BOX x BOX pixels of luminance, after the luminance was divided by the
  rectangle's mean. k is 1 when the realtime image holds the reference's detail
  at that size, and below 1 when a filter averaged the detail away. Noise in
  the realtime image that is independent of the reference does not change k.
  Noise in the reference lowers k.

It first prints the median and the 75th and 90th percentile of deviation / mean
over the pixels whose mean luminance is above 0.0001.

    uv run --with numpy --with OpenEXR python \
      tools/reference-capture/validation/survey_regions.py \
      target/benchmark-captures bathroom cabinet:260:310:500:390
"""
import argparse
from pathlib import Path

import numpy as np
import OpenEXR

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def rgb(path):
    channels = OpenEXR.File(str(path)).channels()
    pixels = next(value.pixels for value in channels.values() if value.pixels.ndim == 3)
    return pixels[..., :3].astype(np.float64)


def box_means(values, box):
    height, width = values.shape[0] // box * box, values.shape[1] // box * box
    return values[:height, :width].reshape(height // box, box, width // box, box).mean(axis=(1, 3))


def differences(values, box):
    means = box_means(values / values.mean(), box)
    return np.concatenate([np.diff(means, axis=0).ravel(), np.diff(means, axis=1).ravel()])


def detail_slope(realtime, reference, box):
    d_realtime, d_reference = differences(realtime, box), differences(reference, box)
    return float((d_realtime * d_reference).sum() / (d_reference * d_reference).sum())


def rectangle(text):
    name, *corners = text.split(":")
    if len(corners) != 4:
        raise argparse.ArgumentTypeError(f"{text}: expected name:x0:y0:x1:y1")
    return name, *(int(corner) for corner in corners)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("scene")
    parser.add_argument("rectangles", nargs="*", type=rectangle)
    parser.add_argument("--box", type=int, default=4, help="width in pixels of the means that the detail slope compares")
    arguments = parser.parse_args()

    stem = arguments.directory / arguments.scene
    reference = rgb(f"{stem}-reference.exr") @ LUMINANCE
    realtime = rgb(f"{stem}-realtime.exr") @ LUMINANCE
    deviation_file = rgb(f"{stem}-deviation.exr")
    deviation, mean = deviation_file[..., 0], deviation_file[..., 1]

    lit = mean > 1e-4
    median, upper, highest = 100 * np.percentile(deviation[lit] / mean[lit], [50, 75, 90])
    print(f"{arguments.scene}: deviation / mean per pixel: median {median:.1f}%, "
          f"75th percentile {upper:.1f}%, 90th percentile {highest:.1f}%")
    for name, x0, y0, x1, y1 in arguments.rectangles:
        area = (slice(y0, y1), slice(x0, x1))
        brightness = realtime[area].mean() / reference[area].mean()
        share = 100 * deviation[area].sum() / mean[area].sum()
        slope = detail_slope(realtime[area], reference[area], arguments.box)
        print(f"  {name}: brightness {brightness:.3f}, deviation {share:.1f}%, "
              f"detail at {arguments.box} x {arguments.box} pixels {slope:.3f}")


if __name__ == "__main__":
    main()
