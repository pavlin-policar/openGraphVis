"""The animated layout on the animation page.

Runs one continuous ForceAtlas2 layout of the digits k-nearest-neighbor
graph, keeping a snapshot every few iterations through a callback, and writes
the result as a GIF.

    python docs/scripts/animation_figures.py

Needs matplotlib. Pillow writes the GIF, so no ffmpeg is required.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

import openGraphVis  # noqa: E402

IMAGES = Path(__file__).resolve().parents[1] / "source" / "images"

N_ITER = 300
EVERY = 3
FPS = 20


class Recorder(openGraphVis.Callback):
    """Keep a snapshot of the layout every time it is called."""

    def __init__(self):
        self.frames = []

    def optimization_about_to_start(self):
        self.frames.clear()

    def __call__(self, state):
        # `state.embedding` is already a copy, so retaining it is safe.
        self.frames.append(np.asarray(state.embedding))


def digits_graph():
    from sklearn.datasets import load_digits
    from sklearn.neighbors import kneighbors_graph

    X, y = load_digits(return_X_y=True)
    graph = kneighbors_graph(X, n_neighbors=15, mode="connectivity")
    return graph.maximum(graph.T).tocsr(), y


def main():
    graph, labels = digits_graph()

    recorder = Recorder()
    layout = openGraphVis.ForceAtlas2(
        n_iter=N_ITER,
        random_state=0,
        n_jobs=-1,
        callbacks=recorder,
        callbacks_every_iters=EVERY,
    ).fit(graph, initialization="random")

    frames = list(recorder.frames)
    if not np.array_equal(frames[-1], np.asarray(layout)):
        frames.append(np.asarray(layout))
    print(f"{len(frames)} frames over {N_ITER} iterations")

    # The view is fixed to where the layout ends up, so the graph is watched
    # expanding into its final extent rather than being followed by the
    # camera. Per-frame limits would hide the expansion entirely.
    #
    # Centred on the final layout's own bounding box: a force layout is free
    # to drift away from the origin, and a window centred there clips it.
    final = frames[-1]
    centre = (final.max(axis=0) + final.min(axis=0)) / 2
    span = np.ptp(final, axis=0).max() / 2 * 1.10

    # 4.5 x 100 is exactly 450 pixels. A figure size whose pixel count is not
    # an integer (4.6 x 100 is 459.99...) gets truncated in one place and
    # rounded in another, and every row of the saved frame ends up shifted one
    # pixel from the last -- the animation comes out sheared.
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=100)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(centre[0] - span, centre[0] + span)
    ax.set_ylim(centre[1] - span, centre[1] + span)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    scatter = ax.scatter(
        *frames[0].T, c=labels, s=6, cmap="tab10", linewidths=0, alpha=0.85
    )
    caption = ax.text(
        0.02, 0.02, "", transform=ax.transAxes, fontsize=10, color="#5a6b7d"
    )

    def draw(index):
        scatter.set_offsets(frames[index])
        caption.set_text(f"iteration {min(index * EVERY, N_ITER)}")
        return scatter, caption

    # blit=False: blitting caches a background and redraws only the animated
    # artists, which is what an interactive backend wants. A writer saving to
    # a file grabs the whole canvas, and with blitting on it grabs one that
    # was never fully drawn -- the frames come out at the wrong zoom.
    animation = FuncAnimation(
        fig, draw, frames=len(frames), interval=1000 // FPS, blit=False
    )

    out = IMAGES / "forceatlas2-digits.gif"
    animation.save(out, writer=PillowWriter(fps=FPS), dpi=100)
    plt.close(fig)
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
