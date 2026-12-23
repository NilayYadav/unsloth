# --- staging only: a slow engine that draws one numbered picture after the other ---
import os as _os

if _os.environ.get("SLOW_FAKE_ENGINE"):
    import threading as _th, time as _t

    _fake = {"progress": None, "cancel": None}
    _real_status = DiffusionBackend.status

    def _status(self):
        self_state, self._state = self._state, None
        try:
            base = _real_status(self)
        finally:
            self._state = self_state
        return {
            **base,
            "loaded": True,
            "repo_id": "unsloth/FLUX.3-klein-GGUF",
            "display_repo_id": "unsloth/FLUX.3-klein-GGUF",
            "family": "flux.3-klein",
            "base_repo": "unsloth/FLUX.3-klein",
            "device": "cpu",
            "dtype": "bfloat16",
            "model_kind": "gguf",
            "gguf_filename": "FLUX.3-klein-Q4_K_M.gguf",
            "workflows": ["txt2img"],
        }

    def _picture(number, seed, w, h):
        import colorsys
        from PIL import Image, ImageDraw, ImageFont

        hue = lambda d, v: tuple(
            int(255 * c) for c in colorsys.hsv_to_rgb((seed * 0.23 + d) % 1, 0.55, v)
        )
        im = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(im)
        for y in range(h):
            a, b = hue(0, 0.95), hue(0.12, 0.55)
            f = y / h
            d.line([(0, y), (w, y)], fill = tuple(int(p + (q - p) * f) for p, q in zip(a, b)))
        d.ellipse([w * 0.62, h * 0.12, w * 0.82, h * 0.32], fill = (255, 246, 214))
        d.polygon([(0, h), (w * 0.35, h * 0.5), (w * 0.72, h)], fill = hue(0.3, 0.4))
        d.polygon([(w * 0.4, h), (w * 0.75, h * 0.58), (w, h * 0.8), (w, h)], fill = hue(0.3, 0.3))
        d.text(
            (w * 0.06, h * 0.05),
            str(number),
            fill = "white",
            font = ImageFont.load_default(size = h // 4),
        )
        d.text(
            (w * 0.06, h * 0.9),
            f"seed {seed}",
            fill = "white",
            font = ImageFont.load_default(size = h // 18),
        )
        return im

    def _generate(
        self,
        *,
        seed = None,
        batch_size = 1,
        width = None,
        height = None,
        steps = 4,
        **_kw,
    ):
        try:
            from . import finished_images as fi
            early = fi.current()
        except ImportError:
            early = None
        seed = 7 if seed is None else int(seed)
        images = []
        steps = int(steps or 4)
        total = steps * batch_size
        cancel = _th.Event()
        _fake["cancel"] = cancel

        def result():
            return {
                "images": list(images),
                "seed": seed,
                "seeds": [seed + i for i in range(len(images))],
                "repo_id": "unsloth/FLUX.3-klein-GGUF",
                "model_kind": "gguf",
                "gguf_filename": "FLUX.3-klein-Q4_K_M.gguf",
                "workflow": "txt2img",
            }

        try:
            for i in range(batch_size):
                for s in range(steps):
                    done = i * steps + s
                    _fake["progress"] = {
                        "active": True,
                        "step": done,
                        "total_steps": total,
                        "fraction": done / total,
                        "eta_seconds": float((total - done) * SLOW),
                    }
                    if cancel.wait(SLOW):
                        raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                images.append(_picture(i + 1, seed + i, int(width or 1024), int(height or 1024)))
                if early is not None and i + 1 < batch_size:
                    early.offer(images, result)
            return result()
        finally:
            _fake["progress"] = _fake["cancel"] = None

    SLOW = float(_os.environ["SLOW_FAKE_ENGINE"])

    def _cancel(self, *a, **k):
        c = _fake["cancel"]
        if c is not None:
            c.set()
        return c is not None

    DiffusionBackend.status = _status
    DiffusionBackend.generate = _generate
    DiffusionBackend.cancel_generate = _cancel
    DiffusionBackend.generate_progress = lambda self: _fake["progress"] or {
        "active": False,
        "step": 0,
        "total_steps": 0,
        "fraction": 0.0,
        "eta_seconds": None,
    }
    DiffusionBackend.is_loaded = property(lambda self: True)
