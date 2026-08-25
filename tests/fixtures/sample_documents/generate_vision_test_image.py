"""Generate the synthetic image used by the Vision LLM integration test.

The captioning test needs an image that carries *readable content* (text plus a
simple chart), not a photograph: the assertions only check that a caption came
back and is non-trivial, and a synthetic image keeps the repository free of any
real-world picture.

Usage:
    python tests/fixtures/sample_documents/generate_vision_test_image.py

Output:
    tests/fixtures/sample_documents/vision_test_image.png
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUTPUT = Path(__file__).parent / "vision_test_image.png"

WIDTH, HEIGHT = 960, 540
BG = (255, 255, 255)
INK = (32, 32, 32)
BAR = (70, 120, 200)
GRID = (200, 200, 200)

TITLE = "Retrieval Quality by Variant"
SUBTITLE = "Synthetic test image - Hit Rate@5 (%)"
BARS = [("dense", 62), ("sparse", 55), ("hybrid", 78), ("hybrid+rerank", 86)]


def create_vision_test_image() -> Path:
    """Draw a titled bar chart with axis labels and write it to OUTPUT."""
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    draw.text((40, 30), TITLE, fill=INK)
    draw.text((40, 52), SUBTITLE, fill=INK)

    plot_left, plot_right = 90, WIDTH - 60
    plot_top, plot_bottom = 100, HEIGHT - 80

    # Y grid lines every 20% so the chart reads as a chart, not as noise.
    for pct in range(0, 101, 20):
        y = plot_bottom - (plot_bottom - plot_top) * pct / 100
        draw.line([(plot_left, y), (plot_right, y)], fill=GRID)
        draw.text((plot_left - 40, y - 6), f"{pct:>3}%", fill=INK)

    draw.line([(plot_left, plot_top), (plot_left, plot_bottom)], fill=INK)
    draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill=INK)

    slot = (plot_right - plot_left) / len(BARS)
    bar_width = slot * 0.5
    for index, (label, value) in enumerate(BARS):
        center = plot_left + slot * (index + 0.5)
        height = (plot_bottom - plot_top) * value / 100
        draw.rectangle(
            [center - bar_width / 2, plot_bottom - height, center + bar_width / 2, plot_bottom],
            fill=BAR,
        )
        draw.text((center - bar_width / 2, plot_bottom - height - 16), f"{value}%", fill=INK)
        draw.text((center - bar_width / 2, plot_bottom + 10), label, fill=INK)

    draw.text((40, HEIGHT - 40), "Source: generated fixture, no real data", fill=INK)

    image.save(OUTPUT, format="PNG", optimize=True)
    return OUTPUT


if __name__ == "__main__":
    path = create_vision_test_image()
    print(f"Wrote {path} ({path.stat().st_size} bytes)")
