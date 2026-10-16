"""
Scan enhancement + object removal (inpainting).

Enhancement ops (classic CV, always available):
    deskew · denoise · flatten (remove background/gradients) · contrast (CLAHE)
    · sharpen · grayscale · binarize (B/W text) · white_balance · upscale ·
    rotate · despeckle · invert · brightness · saturation

Inpainting ("remove object / remove text and rebuild the background"):

1. **iopaint (LaMa / MAT / FcF …)** — used when installed
   (``pip install iopaint``).  Both the CLI (``iopaint run …``) and the Python
   API are tried, so version differences do not matter.
2. **OpenCV** — ``cv2.inpaint`` (Telea + Navier-Stokes blend) with a
   multi-scale pass; always present because ``opencv-python`` is a requirement.
   Quality is lower than LaMa on photos, perfect on scans/documents.
3. **Solid fill** — last resort (average background colour).

Pages are updated in place: when a page is one big scan image the *embedded
image itself* is replaced (``Page.replace_image``), so an OCR/text layer stays
intact; otherwise the page is re-rasterised.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
except Exception:                                       # pragma: no cover
    cv2 = None

import pymupdf as fitz

# --------------------------------------------------------------------------- #
# Inpainting
# --------------------------------------------------------------------------- #
class Inpainter:
    """Detects the best available inpainting backend."""

    def __init__(self):
        self.available_kind = "none"
        self.detail = ""
        self._cli = None
        self._api = None
        self._detect()

    def _detect(self):
        # 1) iopaint CLI
        exe = shutil.which("iopaint")
        if exe:
            self._cli = [exe, "run"]
        elif self._module_available("iopaint"):
            self._cli = [sys.executable, "-m", "iopaint", "run"]
        if self._cli:
            try:
                out = subprocess.run(self._cli + ["--help"], capture_output=True, text=True,
                                     timeout=60)
                if out.returncode == 0:
                    self.available_kind = "iopaint-cli"
                    self.detail = "IOPaint (LaMa) — command line"
                    return
            except Exception:
                pass
        # 2) iopaint python API
        try:
            from iopaint.model_manager import ModelManager       # noqa: F401
            self._api_imports = True
            self.available_kind = "iopaint-api"
            self.detail = "IOPaint (LaMa) — python API"
            return
        except Exception:
            pass
        # 3) OpenCV
        if cv2 is not None:
            self.available_kind = "cv2"
            self.detail = "OpenCV inpainting (install 'iopaint' for AI-level removal)"

    @staticmethod
    def _module_available(name: str) -> bool:
        try:
            import importlib.util
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False

    # ------------------------------------------------------------------ public
    def inpaint(self, img: Image.Image, mask: Image.Image, model: str = "lama",
                radius: int = 6) -> Image.Image:
        """img/mask are PIL images of the same size (mask: white = remove)."""
        if self.available_kind.startswith("iopaint"):
            try:
                return self._inpaint_iopaint(img, mask, model)
            except Exception:
                pass
        if cv2 is not None:
            return self._inpaint_cv2(img, mask, radius)
        return self._inpaint_fill(img, mask)

    def _inpaint_iopaint(self, img, mask, model) -> Image.Image:
        with tempfile.TemporaryDirectory() as tmp:
            ip = os.path.join(tmp, "in.png")
            mp = os.path.join(tmp, "mask.png")
            out = os.path.join(tmp, "out")
            os.makedirs(out, exist_ok=True)
            img.convert("RGB").save(ip)
            mask.convert("L").save(mp)
            if self.available_kind == "iopaint-cli":
                cmd = list(self._cli) + [f"--model={model}", "--device=cpu",
                                        f"--image={ip}", f"--mask={mp}", f"--output={out}"]
                subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=True)
                files = [f for f in os.listdir(out) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                if not files:
                    raise RuntimeError("iopaint produced no output")
                return Image.open(os.path.join(out, files[0])).convert("RGB")
            # python API path (older iopaint versions)
            from iopaint.model_manager import ModelManager            # type: ignore
            try:
                from iopaint.schema import InpaintRequest             # type: ignore
                cfg = InpaintRequest()
            except Exception:
                cfg = None
            mgr = ModelManager(name=model, device="cpu")
            res = mgr(np.asarray(img.convert("RGB")), np.asarray(mask.convert("L")), config=cfg)
            if isinstance(res, tuple):
                res = res[0]
            arr = np.asarray(res)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, :3]
            return Image.fromarray(arr.astype("uint8")).convert("RGB")

    def _inpaint_cv2(self, img, mask, radius=6) -> Image.Image:
        rgb = np.asarray(img.convert("RGB"))
        m = np.asarray(mask.convert("L"))
        m = (m > 40).astype(np.uint8) * 255
        if cv2 is None or m.sum() == 0:
            return self._inpaint_fill(img, mask)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        # grow the mask a little so no dark halo of the removed object stays
        kernel = np.ones((3, 3), np.uint8)
        grown = cv2.dilate(m, kernel, iterations=2)
        # two scales: Navier-Stokes first (smooth), then Telea for the detail pass
        try:
            out1 = cv2.inpaint(bgr, grown, max(3, int(radius)), cv2.INPAINT_NS)
            out2 = cv2.inpaint(out1, grown, max(3, int(radius)), cv2.INPAINT_TELEA)
        except Exception:
            out2 = cv2.inpaint(bgr, grown, max(3, int(radius)), cv2.INPAINT_TELEA)
        # feather the seam so the patch does not show a hard edge
        alpha = cv2.GaussianBlur(grown, (0, 0), 3).astype(np.float32) / 255.0
        alpha = cv2.merge([alpha, alpha, alpha])
        merged = (out2.astype(np.float32) * alpha +
                  bgr.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_BGR2RGB))

    def _inpaint_fill(self, img, mask) -> Image.Image:
        rgb = np.asarray(img.convert("RGB")).copy()
        m = np.asarray(mask.convert("L")) > 40
        if m.any():
            keep = rgb[~m]
            fill = keep.mean(axis=0) if len(keep) else np.array([255, 255, 255])
            rgb[m] = fill.astype(np.uint8)
        return Image.fromarray(rgb)

    # ------------------------------------------------------- page-level helper
    def inpaint_page_region(self, page, rect, dpi: float = 200.0, pad: float = 3.0,
                            model: str = "lama", radius: int = 6) -> dict:
        """Remove whatever is inside ``rect`` and rebuild the background."""
        r = fitz.Rect(rect) + (-pad, -pad, pad, pad)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=r, alpha=False)
        if pix.width < 2 or pix.height < 2:
            return {"ok": False, "error": "region too small"}
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        mask = Image.new("L", img.size, 0)
        mdraw = Image.new("L", img.size, 0)
        from PIL import ImageDraw
        d = ImageDraw.Draw(mdraw)
        ox = (rect[0] - r.x0) * zoom if isinstance(rect, (list, tuple)) else (rect.x0 - r.x0) * zoom
        oy = (rect[1] - r.y0) * zoom if isinstance(rect, (list, tuple)) else (rect.y0 - r.y0) * zoom
        rr = fitz.Rect(rect)
        d.rectangle([ox, oy, ox + rr.width * zoom, oy + rr.height * zoom], fill=255)
        mask = mdraw
        out = self.inpaint(img, mask, model=model, radius=radius)
        data = _pil_to_png(out)
        page.insert_image(r, stream=data, overlay=True)
        return {"ok": True, "engine": self.available_kind, "rect": list(r)}

    def remove_text_pixels(self, page, rects, dpi: float = 200.0, model: str = "lama") -> dict:
        """Remove printed text (mask = the given boxes) and rebuild the paper."""
        if not rects:
            return {"ok": False, "error": "nothing to remove"}
        area = fitz.Rect(rects[0])
        for r in rects[1:]:
            area |= fitz.Rect(r)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=area, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        from PIL import ImageDraw
        mask = Image.new("L", img.size, 0)
        d = ImageDraw.Draw(mask)
        for r in rects:
            rr = fitz.Rect(r)
            d.rectangle([(rr.x0 - area.x0) * zoom, (rr.y0 - area.y0) * zoom,
                         (rr.x1 - area.x0) * zoom, (rr.y1 - area.y0) * zoom], fill=255)
        out = self.inpaint(img, mask, model=model)
        page.insert_image(area, stream=_pil_to_png(out), overlay=True)
        return {"ok": True, "engine": self.available_kind, "boxes": len(rects)}


def _pil_to_png(img: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Enhancement operations
# --------------------------------------------------------------------------- #
def _to_cv(img: Image.Image):
    if cv2 is None:
        return None
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _from_cv(arr) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def estimate_skew(img: Image.Image, max_angle: float = 10.0, step: float = 0.25) -> float:
    """Estimate page skew with a projection-profile search (numpy/cv2)."""
    gray = np.asarray(img.convert("L"))
    if gray.size == 0:
        return 0.0
    if cv2 is not None:
        small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    else:
        small = gray[::2, ::2]
    bw = (small < 160).astype(np.float32)
    h, w = bw.shape
    if bw.sum() < 50:
        return 0.0
    best_angle, best_score = 0.0, -1.0
    for ang in np.arange(-max_angle, max_angle + 1e-6, step):
        if cv2 is not None:
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            rot = cv2.warpAffine(bw, mat, (w, h), flags=cv2.INTER_NEAREST)
        else:
            rot = np.rot90(bw, int(round(ang / 90.0)))
        profile = rot.sum(axis=1)
        score = float((profile ** 2).sum())
        if score > best_score:
            best_score, best_angle = score, float(ang)
    return best_angle


def enhance_image(img: Image.Image, ops, params=None) -> Image.Image:
    """Apply a list of enhancement ops to a PIL image."""
    params = params or {}
    out = img.convert("RGB")
    ops = list(ops or [])

    if "rotate" in ops or params.get("rotate"):
        out = out.rotate(float(params.get("rotate") or 0), expand=True, fillcolor="white")

    if "deskew" in ops:
        angle = params.get("skew")
        if angle is None:
            angle = estimate_skew(out)
        if angle:
            out = _rotate_keep_size(out, -float(angle))

    if "grayscale" in ops:
        out = ImageOps.grayscale(out).convert("RGB")

    if "flatten" in ops or "remove_background" in ops:
        arr = np.asarray(out.convert("L")).astype(np.float32)
        k = int(params.get("flatten_kernel") or 41)
        if cv2 is not None:
            bg = cv2.medianBlur(arr.astype(np.uint8), k if k % 2 else k + 1).astype(np.float32)
        else:
            bg = np.asarray(Image.fromarray(arr.astype(np.uint8)).filter(
                ImageFilter.MedianFilter(size=9)), dtype=np.float32)
        norm = np.clip(arr / np.maximum(bg, 1.0) * 255.0, 0, 255).astype(np.uint8)
        out = Image.fromarray(norm).convert("RGB")

    if "contrast" in ops:
        amount = float(params.get("contrast") or 1.0)
        if cv2 is not None and params.get("clahe", True):
            lab = cv2.cvtColor(np.asarray(out.convert("RGB")), cv2.COLOR_RGB2LAB)
            l_, a_, b_ = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=float(params.get("clahe_clip") or 2.0),
                                    tileGridSize=(8, 8))
            l_ = clahe.apply(l_)
            out = Image.fromarray(cv2.cvtColor(cv2.merge((l_, a_, b_)), cv2.COLOR_LAB2RGB))
        else:
            out = ImageOps.autocontrast(out.convert("L")).convert("RGB")
        if amount != 1.0:
            out = Image.fromarray(np.clip(
                (np.asarray(out.convert("L")).astype(np.float32) - 128) * amount + 128,
                0, 255).astype(np.uint8)).convert("RGB")

    if "white_balance" in ops:
        arr = np.asarray(out.convert("RGB")).astype(np.float32)
        means = arr.reshape(-1, 3).mean(axis=0)
        gray = means.mean()
        for i in range(3):
            if means[i] > 1:
                arr[:, :, i] = np.clip(arr[:, :, i] * (gray / means[i]), 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))

    if "denoise" in ops:
        strength = int(params.get("denoise") or 7)
        if cv2 is not None:
            arr = np.asarray(out.convert("RGB"))
            out = Image.fromarray(cv2.fastNlMeansDenoisingColored(
                arr, None, strength, strength, 7, 21))
        else:
            out = out.filter(ImageFilter.MedianFilter(size=3))

    if "despeckle" in ops and cv2 is not None:
        arr = np.asarray(out.convert("L"))
        out = Image.fromarray(cv2.medianBlur(arr, 3)).convert("RGB")

    if "sharpen" in ops:
        pct = int(params.get("sharpen") or 130)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=pct, threshold=2))

    if "binarize" in ops:
        threshold = params.get("threshold")
        if cv2 is not None:
            gray = np.asarray(out.convert("L"))
            if threshold:
                _, bw = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
            else:
                bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY,
                                           int(params.get("block") or 31),
                                           int(params.get("C") or 12))
            out = Image.fromarray(bw).convert("RGB")
        else:
            out = out.convert("L").point(lambda v: 255 if v > 128 else 0).convert("RGB")

    if "brightness" in ops or "saturation" in ops:
        from PIL import ImageEnhance
        if params.get("brightness"):
            out = ImageEnhance.Brightness(out).enhance(float(params["brightness"]))
        if params.get("saturation"):
            out = ImageEnhance.Color(out).enhance(float(params["saturation"]))

    if "invert" in ops:
        out = ImageOps.invert(out.convert("RGB"))

    if "upscale" in ops:
        factor = float(params.get("upscale") or 2.0)
        factor = max(1.0, min(4.0, factor))
        if factor > 1.0:
            w, h = int(out.width * factor), int(out.height * factor)
            if cv2 is not None:
                arr = np.asarray(out.convert("RGB"))
                out = Image.fromarray(cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4))
                if params.get("detail", True):
                    arr = cv2.detailEnhance(np.asarray(out)[:, :, ::-1], sigma_s=8, sigma_r=0.12)
                    out = Image.fromarray(arr[:, :, ::-1])
            else:
                out = out.resize((w, h), Image.LANCZOS)
    return out


def _rotate_keep_size(img: Image.Image, angle: float) -> Image.Image:
    """Rotate and crop back to the original canvas (deskew)."""
    if not angle:
        return img
    w, h = img.size
    if cv2 is not None:
        arr = np.asarray(img.convert("RGB"))
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        rot = cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        return Image.fromarray(rot)
    return img.rotate(float(angle), resample=Image.BICUBIC, fillcolor="white")


# --------------------------------------------------------------------------- #
# Page-level operations
# --------------------------------------------------------------------------- #
def full_page_image_xref(page):
    """xref of a single image covering (nearly) the whole page, else None."""
    try:
        infos = page.get_image_info(xrefs=True)
    except Exception:
        return None
    area = page.rect.get_area() or 1.0
    best, best_ratio = None, 0.0
    for inf in infos:
        r = fitz.Rect(inf.get("bbox", (0, 0, 0, 0)))
        ratio = (r & page.rect).get_area() / area
        if ratio > best_ratio:
            best_ratio, best = ratio, inf
    if best is not None and best_ratio >= 0.85 and best.get("xref"):
        return best["xref"]
    return None


def process_page(rec, pno, ops, params=None, *, inpainter: Inpainter | None = None,
                 dpi: float = 200.0, replace_embedded=True) -> dict:
    """Enhance one page (scan cleanup) — keeps the text layer when possible."""
    page = rec["doc"][pno]
    params = dict(params or {})
    ops = list(ops or [])
    inpainter = inpainter or INPAINTER

    if "remove_text" in ops:
        rects = [fitz.Rect(b) for b in (params.get("text_rects") or [])]
        if not rects:
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type", 0) == 0 and block.get("bbox"):
                    rects.append(fitz.Rect(block["bbox"]))
            for w in (rec.get("ocr", {}).get(pno) or []):
                if (w.get("text") or "").strip():
                    rects.append(fitz.Rect(w["bbox"]))
        res = inpainter.remove_text_pixels(page, rects, dpi=dpi,
                                           model=params.get("model") or "lama")
        if params.get("then_ocr") and rec.get("ocr") is not None:
            rec["ocr"].pop(pno, None)
        return {"ok": True, "op": "remove_text", **res}

    xref = full_page_image_xref(page)
    if replace_embedded and xref and not params.get("force_raster"):
        raw = rec["doc"].extract_image(xref)
        try:
            img = Image.open(__import__("io").BytesIO(raw["image"]))
        except Exception:
            img = None
        if img is not None:
            out = enhance_image(img, ops, params)
            import io as _io
            buf = _io.BytesIO()
            ext = raw.get("ext", "png").lower()
            if ext in ("jpg", "jpeg"):
                out.convert("RGB").save(buf, format="JPEG", quality=int(params.get("jpg_quality") or 88))
            else:
                out.convert("RGB").save(buf, format="PNG", optimize=True)
            page.replace_image(xref, stream=buf.getvalue())
            return {"ok": True, "mode": "embedded-image-replaced", "xref": xref,
                    "size": [out.width, out.height]}

    # otherwise: rasterise the page, enhance, and write it back as one image
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    out = enhance_image(img, ops, params)
    buf = __import__("io").BytesIO()
    out.convert("RGB").save(buf, format="JPEG", quality=int(params.get("jpg_quality") or 88))
    if params.get("flatten_replace"):
        from .editing import redact_rects
        redact_rects(page, [page.rect], text=True, images=True, line_art=True)
    page.insert_image(page.rect, stream=buf.getvalue(), overlay=True)
    return {"ok": True, "mode": "page-rasterised", "size": [out.width, out.height]}


INPAINTER = Inpainter()


def engine_report() -> dict:
    return {"inpaint": INPAINTER.available_kind, "inpaint_detail": INPAINTER.detail,
            "opencv": cv2 is not None,
            "cv2_version": (cv2.__version__ if cv2 is not None else None)}
