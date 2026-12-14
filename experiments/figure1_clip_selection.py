"""Compute the Figure-1 selective interaction query on CLIP (image-text game).

Storyline: a user looks at an image-text pair scored by CLIP and asks a *targeted*
question -- "does the similarity score rely on an interaction between the caption
word 'dog' and the dog region of the image?". The queried interactions are the
(patch, token) pairs for that one token: 49 of the 1,653 pairwise interactions.

All queried pairs share the token as pivot (greedy drop-one set cover picks it
automatically), so OddSHAP-SIQ answers with TWO first-order OddSHAP solves on the
shifted sub-games ``v^{+t}`` (token forced into every coalition) and ``v^{-t}``
(token masked out) and differences them: ``phi_{p,t} = phi_p(v^{+t}) - phi_p(v^{-t})``.
OddSHAP requires paired sampling (per-target strategy); with a single pivot that
strategy costs nothing: the full budget goes to one paired sample on the reduced game.

The CLIP cooperative game follows FIxLIP (Baniecki et al., NeurIPS 2025;
https://github.com/hbaniecki/fixlip, MIT license): players are image patches and
caption tokens; removing a patch zeroes its pixels, removing a token masks it via
the text attention mask; the payoff is CLIP's image-text logit. The example image
(``assets/dog_and_hydrant.png``) is the FIxLIP running example (MS-COCO).

Requires ``transformers`` (not part of the locked project deps):
``uv pip install transformers``. Downloads ``openai/clip-vit-base-patch32`` on
first use; runs in ~1 min on Apple Silicon (MPS), a few minutes on CPU.

Usage:
    uv run python experiments/figure1_clip_selection.py

Outputs ``results/figure1_clip/{results.npz,meta.json}``, consumed by
``paper_plot_scripts/plot_figure1_clip.py``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# torch (CLIP) and lightgbm (OddSHAP's tree surrogate) each bundle their own OpenMP
# runtime; on macOS the two thread pools clash. As in benchmark_budget_mse.py with
# --include-shapleig, OpenMP is forced single-threaded before numpy/torch/lightgbm are
# imported, and torch is imported first.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402  (keep above the lazy lightgbm import inside OddSHAP)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from shapiq import Game  # noqa: E402
from shapiq.approximator.regression.oddshap import OddSHAP  # noqa: E402

from selection_shap import SelectionOddSHAP  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
ASSET_IMAGE = Path(__file__).resolve().parent / "assets" / "dog_and_hydrant.png"
OUT = _REPO / "results" / "figure1_clip"

MODEL_ID = "openai/clip-vit-base-patch32"
CAPTION = "a white dog next to a yellow hydrant"
BUDGET = 8192          # per selective query (matches FIxLIP's example image budget 2^13)
MANUAL_BUDGET = 4096   # per shifted sub-game illustration run (same as each internal solve)


class ClipVisionLanguageGame(Game):
    """CLIP image-text similarity as a cooperative game (after FIxLIP, MIT).

    Players ``0..G*G-1`` are image patches (row-major grid), players ``G*G..`` are
    caption tokens (BOS/EOS excluded). ``v(S)`` is the image-text logit of the
    masked pair; the game is normalised so that ``v(emptyset) = 0``.
    """

    def __init__(self, model, processor, image, text, batch_size=64):
        self.model = model
        self.processor = processor
        self.batch_size = batch_size

        inputs = processor(images=image, text=text, return_tensors="pt", padding=True)
        self.input_ids = inputs["input_ids"]            # (1, L) incl. BOS/EOS
        self.base_pixels = inputs["pixel_values"]       # (1, C, H, W)

        emb = model.vision_model.embeddings
        self.image_size = emb.image_size
        self.patch_size = emb.patch_size
        self.grid = self.image_size // self.patch_size
        self.n_players_image = self.grid**2
        self.n_players_text = self.input_ids.size(1) - 2

        n = self.n_players_image + self.n_players_text
        probe = np.zeros((2, n), dtype=bool)
        probe[1, :] = True
        vals = self.value_function(probe)
        self.empty_value, self.full_value = float(vals[0]), float(vals[1])
        super().__init__(n_players=n, normalize=True, normalization_value=self.empty_value)

    def _pixel_masks(self, coal_img: torch.Tensor) -> torch.Tensor:
        """Expand patch-level coalitions ``(m, G*G)`` to pixel masks ``(m, 1, H, W)``."""
        m = coal_img.shape[0]
        masks = (
            coal_img.reshape(m, self.grid, self.grid, 1, 1)
            .expand(m, self.grid, self.grid, self.patch_size, self.patch_size)
            .permute(0, 1, 3, 2, 4)
            .reshape(m, 1, self.image_size, self.image_size)
        )
        return masks.to(self.base_pixels.dtype)

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Return the image-text logit of the masked pair for each coalition."""
        coalitions = np.asarray(coalitions, dtype=bool)
        m = coalitions.shape[0]
        coal_img = torch.from_numpy(coalitions[:, : self.n_players_image])
        coal_txt = torch.from_numpy(coalitions[:, self.n_players_image :])

        pixel_values = self.base_pixels * self._pixel_masks(coal_img)  # (m, C, H, W)
        ones = torch.ones(m, 1, dtype=torch.long)
        attention_mask = torch.cat([ones, coal_txt.long(), ones], dim=1)  # keep BOS/EOS
        input_ids = self.input_ids.expand(m, -1)

        outs = []
        device = self.model.device
        for lo in range(0, m, self.batch_size):
            hi = min(lo + self.batch_size, m)
            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids[lo:hi].to(device),
                    attention_mask=attention_mask[lo:hi].to(device),
                    pixel_values=pixel_values[lo:hi].to(device),
                )
            outs.append(torch.diagonal(out.logits_per_image).float().cpu())
        return torch.cat(outs).numpy()


class CountingGame:
    """Callable wrapper that counts model evaluations."""

    def __init__(self, game):
        self.game = game
        self.n_evals = 0

    def __call__(self, coalitions):
        self.n_evals += int(np.asarray(coalitions).shape[0])
        return self.game(coalitions)


def shifted_game(game, n, t, force_in):
    """Reduced (n-1)-player callable for ``v^{+t}`` / ``v^{-t}`` (t removed, order kept)."""
    keep = [i for i in range(n) if i != t]

    def v(coal_red):
        coal_red = np.asarray(coal_red, dtype=bool)
        coal = np.zeros((coal_red.shape[0], n), dtype=bool)
        coal[:, keep] = coal_red
        coal[:, t] = force_in
        return game(coal)

    return v


def selective_query(game, n, token_player, budget, seed):
    """OddSHAP-SIQ on all 49 (patch, token) pairs for one token.

    ``SelectionOddSHAP`` hardcodes the per-target (paired) strategy it requires;
    greedy set cover assigns the shared token pivot, so the whole query runs as
    one paired sample on the reduced game feeding two OddSHAP solves.
    """
    targets = [(p, token_player) for p in range(49)]
    est = SelectionOddSHAP(n=n, target_interaction=targets, random_state=seed)
    counter = CountingGame(game)
    t0 = time.perf_counter()
    iv = est.approximate(budget, counter)
    dt = time.perf_counter() - t0
    phi = np.array([iv[(p, token_player)] for p in range(49)])
    return phi, counter.n_evals, dt


def main():
    """Run the two selective queries and the sub-game illustration; save the results."""
    OUT.mkdir(parents=True, exist_ok=True)
    from transformers import CLIPModel, CLIPProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device}")
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    image = Image.open(ASSET_IMAGE).convert("RGB")
    game = ClipVisionLanguageGame(model, processor, image, CAPTION)
    n = game.n_players
    token_strs = processor.tokenizer.convert_ids_to_tokens(game.input_ids[0].tolist())[1:-1]
    print(f"n={n} ({game.n_players_image} patches + {game.n_players_text} tokens)")
    print(f"tokens: {token_strs}")
    print(f"full={game.full_value:.3f} empty={game.empty_value:.3f}")

    def token_player(word):
        idx = [k for k, t in enumerate(token_strs) if t.replace("</w>", "") == word]
        if len(idx) != 1:
            raise SystemExit(f"token {word!r} not a single token: {token_strs}")
        return game.n_players_image + idx[0]

    t_dog = token_player("dog")
    t_yel = token_player("yellow")
    print(f"player(dog)={t_dog} player(yellow)={t_yel}")

    # --- selective queries ----------------------------------------------------------
    phi_dog, evals_dog, dt = selective_query(game, n, t_dog, BUDGET, seed=0)
    print(f"[dog]    {evals_dog} evals, {dt:.1f}s, "
          f"phi in [{phi_dog.min():.3f}, {phi_dog.max():.3f}]")
    phi_yel, evals_yel, dt = selective_query(game, n, t_yel, BUDGET, seed=1)
    print(f"[yellow] {evals_yel} evals, {dt:.1f}s, "
          f"phi in [{phi_yel.min():.3f}, {phi_yel.max():.3f}]")

    # --- illustration: the two shifted sub-games solved by plain OddSHAP ------------
    phi_sub = {}
    for name, force_in, seed in (("plus", True, 2), ("minus", False, 3)):
        v = shifted_game(game, n, t_dog, force_in)
        odd = OddSHAP(n=n - 1, random_state=seed)
        t0 = time.perf_counter()
        iv = odd.approximate(MANUAL_BUDGET, v)
        print(f"[v^{name}] {MANUAL_BUDGET} evals, {time.perf_counter() - t0:.1f}s")
        phi_sub[name] = np.array([iv[(p,)] for p in range(n - 1)])

    manual_diff = (phi_sub["plus"] - phi_sub["minus"])[:49]
    corr = float(np.corrcoef(manual_diff, phi_dog)[0, 1])
    print(f"corr(official SIQ, manual phi+ - phi-) over 49 patches: {corr:.3f}")

    # sanity: correlation with the answer map of an existing results file, if any
    prev_path = OUT / "results.npz"
    if prev_path.exists():
        prev = np.load(prev_path)
        corr_prev = float(np.corrcoef(prev["phi_dog"], phi_dog)[0, 1])
        print(f"corr(phi_dog, previous run's phi_dog): {corr_prev:.3f}")

    # --- display image (exactly the model input, denormalised) ----------------------
    ip = processor.image_processor
    mean = np.array(ip.image_mean).reshape(3, 1, 1)
    std = np.array(ip.image_std).reshape(3, 1, 1)
    disp = np.clip(game.base_pixels[0].numpy() * std + mean, 0, 1).transpose(1, 2, 0)

    np.savez(
        OUT / "results.npz",
        phi_dog=phi_dog,
        phi_yel=phi_yel,
        phi_plus=phi_sub["plus"],
        phi_minus=phi_sub["minus"],
        display_image=disp,
    )
    meta = dict(
        estimator="SelectionOddSHAP (per-target/paired, greedy set-cover pivot)",
        subgame_estimator="OddSHAP",
        model=MODEL_ID, caption=CAPTION, tokens=token_strs, n=n, grid=game.grid,
        t_dog=t_dog, t_yel=t_yel, budget=BUDGET, manual_budget=MANUAL_BUDGET,
        evals_dog=evals_dog, evals_yel=evals_yel,
        full_value=game.full_value, empty_value=game.empty_value, corr=corr,
        n_pairs_total=n * (n - 1) // 2,
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved", OUT / "results.npz")


if __name__ == "__main__":
    main()
