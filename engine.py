"""Smart Offline Image Sorter 1.1: safe copies, cached embeddings and batching.

The model is loaded on the first scan, not when this module or the GUI opens.
Only original project dependencies plus Python's standard library are used.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import numpy as np
from PIL import Image, ImageOps

VERSION = "1.1.0"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
CATEGORIES_FILE = "categories.json"
UNCATEGORIZED = "Uncategorized (Others)"
MAX_CLUSTER_IMAGES = 2000
DEFAULT_CATEGORIES = {
    "office_people": "people working in an office or office group photo",
    "family_meal": "family enjoying a meal together outdoors or in a backyard",
    "cooking_kitchen": "mother or person cooking food in a kitchen",
    "father_playing_with_kids": "father playing games or sports with kids",
    "factory_workers": "industrial workers working inside a factory",
    "empty_rooms": "an empty home interior or empty office conference room with no people",
    "ganesh_utsav": "Ganesh Utsav festival celebration with Lord Ganesha idol",
}


class ScanCancelled(Exception):
    """Internal cooperative cancellation, caught by process_images."""


def _cancelled(event):
    if event is not None and event.is_set():
        raise ScanCancelled()


def _inside(path, directory):
    """Path-component comparison; handles drive differences and symlinks."""
    try:
        p = os.path.normcase(str(Path(path).resolve()))
        root = os.path.normcase(str(Path(directory).resolve()))
        return os.path.commonpath([p, root]) == root
    except (OSError, ValueError, RuntimeError):
        return False


def sanitize_name(name: str) -> str:
    """Make one Windows-safe folder name; never accept a path."""
    if not isinstance(name, str) or any(c in name for c in '/\\:') or '..' in name:
        raise ValueError("Use a category name, not a folder path.")
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]", "", name.strip().lower())
    cleaned = re.sub(r"[\s-]+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Enter a category name containing letters or numbers.")
    if len(cleaned) > 80:
        raise ValueError("Category names must be at most 80 characters long.")
    reserved = {"con", "prn", "aux", "nul", "others"}
    reserved.update(f"{prefix}{i}" for prefix in ("com", "lpt") for i in range(1, 10))
    if cleaned in reserved:
        raise ValueError(f"'{cleaned}' is reserved. Choose another category name.")
    return cleaned


def _atomic_json(path, data):
    """Replace a settings/report file only after a complete successful write."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".sorter-", suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ImageSorterEngine:
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k",
                 data_dir=None, device="auto", batch_size=16):
        self.data_dir = Path(data_dir or Path(__file__).resolve().parent).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "sorter.log"
        self.cache_path = self.data_dir / "embeddings.db"
        self.categories_path = self.data_dir / CATEGORIES_FILE
        self.report_path = self.data_dir / "last_scan_report.json"
        self.startup_warnings = []
        self.last_move_errors = []
        self.logger = logging.getLogger(f"smart_sorter.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = RotatingFileHandler(self.log_path, maxBytes=2_000_000, backupCount=2,
                                      encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        self.model_name, self.pretrained = model_name, pretrained
        self.device_preference = device
        self.device = "cpu"
        self.batch_size = max(1, min(int(batch_size), 128))
        self.model = self.preprocess = self.tokenizer = self.torch = None
        self._text_cache = None
        self._embedding_dim = None
        self._run_lock = threading.Lock()
        self._run_warnings = []
        try:
            clip_version = importlib.metadata.version("open_clip_torch")
        except importlib.metadata.PackageNotFoundError:
            clip_version = "unknown"
        # An encoder/preprocessing change invalidates embeddings, category edits do not.
        identity = f"{model_name}|{pretrained}|open_clip={clip_version}|exif-rgb-v1"
        self.model_key = hashlib.sha256(identity.encode()).hexdigest()
        try:
            self.categories = self.load_categories()
            self._initialize_database()
        except Exception:
            self.close()
            raise

    @property
    def device_label(self):
        if self.model is None:
            return "Model loads on first scan (Auto / CPU / CUDA)"
        if self.device == "cuda" and self.torch is not None:
            try:
                return f"CUDA: {self.torch.cuda.get_device_name(0)}"
            except Exception:
                return "CUDA GPU"
        return "CPU"

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.cache_path), timeout=15)
        try:
            conn.execute("PRAGMA busy_timeout=15000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_database(self):
        try:
            with self._connect() as db:
                db.execute("CREATE TABLE IF NOT EXISTS embeddings (model_key TEXT NOT NULL, "
                           "file_hash TEXT NOT NULL, dimension INTEGER NOT NULL, vector BLOB NOT NULL, "
                           "PRIMARY KEY (model_key, file_hash))")
                db.execute("CREATE TABLE IF NOT EXISTS outputs (output_root TEXT NOT NULL, "
                           "file_hash TEXT NOT NULL, relative_path TEXT NOT NULL, "
                           "PRIMARY KEY (output_root, file_hash))")
                db.execute("CREATE INDEX IF NOT EXISTS outputs_path ON outputs(output_root, relative_path)")
                # Query required columns now, to catch incompatible files before scanning.
                db.execute("SELECT model_key,file_hash,dimension,vector FROM embeddings LIMIT 1")
                db.execute("SELECT output_root,file_hash,relative_path FROM outputs LIMIT 1")
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(
                f"Cannot open the cache/index at {self.cache_path}. Close other sorter windows. "
                "If it is damaged, keep a backup and rename embeddings.db before restarting. "
                "This also resets saved output tracking; your photographs are untouched."
            ) from exc

    def load_categories(self):
        if not self.categories_path.exists():
            categories = dict(DEFAULT_CATEGORIES)
            _atomic_json(self.categories_path, categories)
            return categories
        try:
            with self.categories_path.open(encoding="utf-8-sig") as f:
                categories = json.load(f)
            if not isinstance(categories, dict):
                raise ValueError("Expected an object mapping category names to descriptions.")
            for name, desc in categories.items():
                if sanitize_name(name) != name or not isinstance(desc, str):
                    raise ValueError(f"Invalid category or description: {name!r}")
            return categories
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read {self.categories_path}: {exc}. "
                             "The file has been preserved. Correct it or rename it to keep a backup.") from exc

    def save_categories(self, categories):
        if self._run_lock.locked():
            raise RuntimeError("Wait for the current scan to finish before changing categories.")
        updated = dict(categories)
        for name, desc in updated.items():
            if sanitize_name(name) != name or not isinstance(desc, str):
                raise ValueError("Invalid category name or description.")
        _atomic_json(self.categories_path, updated)
        self.categories = updated
        self._text_cache = None

    def add_category(self, raw_name, description=""):
        name = sanitize_name(raw_name)
        updated = dict(self.categories)
        updated[name] = description.strip() or name.replace("_", " ")
        self.save_categories(updated)
        return name

    def remove_category(self, cat_name):
        updated = dict(self.categories)
        updated.pop(cat_name, None)
        self.save_categories(updated)

    def _warn(self, message):
        if message not in self._run_warnings:
            self._run_warnings.append(message)
            self.logger.warning(message)

    def load_model(self, device=None):
        requested = device or self.device_preference
        if requested not in ("auto", "cpu", "cuda"):
            raise ValueError("Device must be auto, cpu or cuda.")
        self.device_preference = requested
        try:
            import torch
            import open_clip
        except Exception as exc:
            raise RuntimeError("Could not import PyTorch/OpenCLIP. Run this app using your existing "
                               f"working virtual environment. Original error: {exc}") from exc
        self.torch = torch
        target = "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"
        if requested == "cuda" and target != "cuda":
            raise RuntimeError("CUDA was selected but is unavailable in this virtual environment. "
                               "Select Automatic or CPU, or repair the NVIDIA/PyTorch installation.")
        if self.model is not None:
            if target != self.device:
                try:
                    self.model.to(target)
                    self.device = target
                    self._text_cache = None
                except RuntimeError:
                    if requested != "auto":
                        raise
                    self._use_cpu("Could not activate CUDA; continuing on CPU.")
            return
        try:
            try:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained, device=target)
            except RuntimeError as exc:
                if target != "cuda" or requested != "auto":
                    raise
                self._warn(f"CUDA model initialization failed; trying CPU ({exc}).")
                target = "cpu"
                torch.cuda.empty_cache()
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained, device="cpu")
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            self.model.eval()
            self.device = target
            self._embedding_dim = getattr(getattr(self.model, "visual", None), "output_dim", None)
            self.logger.info("Loaded %s/%s on %s", self.model_name, self.pretrained, self.device)
        except Exception as exc:
            self.model = self.preprocess = self.tokenizer = None
            raise RuntimeError(
                "Could not load the OpenCLIP model. The first use needs its pretrained weights "
                "already cached, or an internet connection to download them. Subsequent use is local. "
                f"Details: {exc}"
            ) from exc

    def _use_cpu(self, reason):
        self.model.to("cpu")
        self.device = "cpu"
        self._text_cache = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        self._warn(reason)

    def _amp_context(self):
        if self.device != "cuda":
            return nullcontext()
        if hasattr(self.torch, "autocast"):
            return self.torch.autocast(device_type="cuda", dtype=self.torch.float16)
        return self.torch.cuda.amp.autocast()

    def _inference_context(self):
        return (self.torch.inference_mode() if hasattr(self.torch, "inference_mode")
                else self.torch.no_grad())

    @staticmethod
    def _is_oom(exc):
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _encode_batch(self, tensors):
        with self._inference_context(), self._amp_context():
            batch = self.torch.stack(tensors).to(self.device)
            features = self.model.encode_image(batch).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return features.cpu().numpy().astype(np.float32, copy=False)

    def _encode_adaptive(self, tensors, event):
        arrays, offset = [], 0
        size = min(self.batch_size, len(tensors))
        while offset < len(tensors):
            _cancelled(event)
            chunk = tensors[offset:offset + size]
            try:
                array = self._encode_batch(chunk)
            except RuntimeError as exc:
                if not self._is_oom(exc) or self.device != "cuda":
                    raise
                # Drop traceback references to the failed GPU batch before retrying.
                exc.__traceback__ = None
                if self.torch is not None:
                    self.torch.cuda.empty_cache()
                if len(chunk) > 1:
                    size = max(1, len(chunk) // 2)
                    self.batch_size = size
                    self._warn(f"GPU memory was full; reduced batch size to {size}.")
                else:
                    self._use_cpu("A single image did not fit in GPU memory; continuing on CPU.")
                    size = 1
                continue
            array = np.asarray(array, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(chunk) or not np.isfinite(array).all():
                raise RuntimeError("The image model returned invalid embeddings.")
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            if (norms <= 1e-12).any():
                raise RuntimeError("The image model returned an empty embedding.")
            arrays.append(array / norms)
            offset += len(chunk)
        return np.concatenate(arrays, axis=0)

    def get_text_embeddings(self):
        names = list(self.categories)
        if not names:
            return [], np.empty((0, self._embedding_dim or 0), dtype=np.float32)
        key = tuple(self.categories.items())
        if self._text_cache is not None and self._text_cache[0] == key:
            return names, self._text_cache[1]
        self.load_model(self.device_preference)
        prompts = [f"a photo of {description}" for description in self.categories.values()]
        vectors = []
        for start in range(0, len(prompts), 32):
            try:
                with self._inference_context(), self._amp_context():
                    tokens = self.tokenizer(prompts[start:start + 32]).to(self.device)
                    feat = self.model.encode_text(tokens).float()
                    feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    vectors.append(feat.cpu().numpy())
            except RuntimeError as exc:
                if self.device != "cuda" or not self._is_oom(exc):
                    raise
                exc.__traceback__ = None
                self._use_cpu("GPU memory was full while encoding categories; continuing on CPU.")
                # Keep CPU selected for this retry, rather than immediately reactivating CUDA.
                saved = self.device_preference
                self.device_preference = "cpu"
                try:
                    return self.get_text_embeddings()
                finally:
                    self.device_preference = saved
        matrix = np.concatenate(vectors).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise RuntimeError("The text model returned invalid embeddings.")
        self._embedding_dim = matrix.shape[1]
        self._text_cache = key, matrix
        return names, matrix

    @staticmethod
    def get_file_md5(filepath):
        """Legacy helper retained; the persistent index uses SHA-256."""
        h = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def get_file_hash(filepath, cancel_event=None):
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                _cancelled(cancel_event)
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _fingerprint(path):
        s = Path(path).stat()
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _prepare_image(self, path):
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            try:
                return self.preprocess(image)
            finally:
                image.close()

    def get_image_embedding(self, filepath):
        self.load_model()
        return self._encode_adaptive([self._prepare_image(filepath)], None)[0]

    def _cached_embedding(self, db, file_hash):
        row = db.execute("SELECT dimension,vector FROM embeddings WHERE model_key=? AND file_hash=?",
                         (self.model_key, file_hash)).fetchone()
        if row is None:
            return None
        try:
            dim, data = row
            array = np.frombuffer(data, dtype="<f4").copy()
            if (array.size != dim or dim < 1 or not np.isfinite(array).all()
                    or (self._embedding_dim and dim != self._embedding_dim)):
                raise ValueError("invalid vector")
            norm = float(np.linalg.norm(array))
            if not 0.95 <= norm <= 1.05:
                raise ValueError("invalid vector length")
            return array / norm
        except (TypeError, ValueError):
            self._warn("An invalid cached embedding was ignored and will be recalculated.")
            return None

    def _save_embedding(self, db, file_hash, embedding):
        array = np.asarray(embedding, dtype="<f4")
        db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)",
                   (self.model_key, file_hash, array.size, array.tobytes()))
        db.commit()

    @staticmethod
    def discover_images(folder, output_folder=None, recursive=True, cancel_event=None):
        root = Path(folder).expanduser().resolve()
        output = Path(output_folder).expanduser().resolve() if output_folder else None
        if not root.is_dir():
            raise ValueError(f"Input folder does not exist: {root}")
        if output is not None and _inside(root, output):
            raise ValueError("The input folder must not equal or be inside the output folder.")
        skipped = {"venv", ".venv", ".git", "__pycache__"}
        paths = []
        def on_error(error):
            raise OSError(f"Cannot read input directory: {error}")
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=on_error):
            _cancelled(cancel_event)
            dirs[:] = sorted(d for d in dirs if d not in skipped
                             and not (Path(directory) / d).is_symlink()
                             and not (output is not None and _inside(Path(directory) / d, output)))
            for name in sorted(files):
                p = Path(directory) / name
                if p.suffix.lower() in VALID_EXTENSIONS and not p.is_symlink() and p.is_file():
                    paths.append(str(p))
            if not recursive:
                break
        return paths

    @staticmethod
    def validate_paths(input_paths, output_folder, source_roots=None):
        if not str(output_folder).strip():
            raise ValueError("Choose an output folder.")
        original = Path(output_folder).expanduser().absolute()
        if original.is_symlink():
            raise ValueError("Choose a real output folder, not a symbolic link.")
        output = original.resolve()
        if output.exists() and not output.is_dir():
            raise ValueError("The output path must be a folder.")
        for root in source_roots or []:
            if _inside(root, output):
                raise ValueError("The input folder must not equal or be inside the output folder.")
        for path in input_paths:
            if _inside(path, output):
                raise ValueError("An input image is inside the output folder. Choose separate input/output locations.")
        return output

    @staticmethod
    def _output_key(output):
        return os.path.normcase(str(Path(output).resolve()))

    @staticmethod
    def _subdirectory(output, parts):
        root = Path(output).resolve()
        current = root
        for part in parts:
            if not part or part in (".", "..") or any(c in part for c in '/\\:'):
                raise ValueError("Unsafe output path.")
            current = current / part
            if current.is_symlink() or not _inside(current, root):
                raise ValueError("An output subfolder is a symbolic link or leaves the output folder.")
        return current

    def _existing_output(self, db, output, file_hash, event):
        row = db.execute("SELECT relative_path FROM outputs WHERE output_root=? AND file_hash=?",
                         (self._output_key(output), file_hash)).fetchone()
        if row is None:
            return None
        rel = Path(row[0])
        if rel.is_absolute() or '..' in rel.parts:
            self._warn("An unsafe saved output path was ignored.")
            return None
        destination = output / rel
        if destination.is_symlink() or not _inside(destination, output) or not destination.is_file():
            return None
        try:
            if self.get_file_hash(destination, event) == file_hash:
                return destination
        except OSError:
            return None
        return None

    def _record_output(self, db, output, file_hash, destination):
        rel = Path(destination).resolve().relative_to(Path(output).resolve()).as_posix()
        db.execute("INSERT OR REPLACE INTO outputs VALUES (?,?,?)",
                   (self._output_key(output), file_hash, rel))
        db.commit()

    @staticmethod
    def _unique_dest_path(directory, filename):
        stem, ext = os.path.splitext(Path(filename).name)
        candidate = Path(directory) / f"{stem}{ext}"
        counter = 1
        while candidate.exists() or candidate.is_symlink():
            candidate = Path(directory) / f"{stem}_{counter}{ext}"
            counter += 1
        return str(candidate)

    def _copy_verified(self, source, directory, file_hash, event=None):
        """Stage a complete copy, verify its bytes, then claim a collision-free name."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        temporary, claimed = None, None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=".sorter-copy-", suffix=".tmp",
                                             delete=False) as dest:
                temporary = Path(dest.name)
                h = hashlib.sha256()
                with open(source, "rb") as src:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        _cancelled(event)
                        dest.write(chunk)
                        h.update(chunk)
                dest.flush()
                os.fsync(dest.fileno())
            if h.hexdigest() != file_hash:
                raise OSError("The source image changed while scanning. Please scan it again.")
            shutil.copystat(source, temporary)
            _cancelled(event)
            while True:
                candidate = Path(self._unique_dest_path(directory, Path(source).name))
                try:
                    with candidate.open("xb"):
                        pass
                    claimed = candidate
                    break
                except FileExistsError:
                    continue
            os.replace(temporary, claimed)
            result, claimed = claimed, None
            return result
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            if claimed is not None:
                claimed.unlink(missing_ok=True)

    def _cluster_labels(self, embeddings, threshold):
        count = len(embeddings)
        if count < 2:
            return np.arange(count)
        if count > MAX_CLUSTER_IMAGES:
            self._warn(f"Clustering skipped for {count} new unclassified images (limit "
                       f"{MAX_CLUSTER_IMAGES}). They are safely copied directly into Others. "
                       "Scan smaller selections to create clusters.")
            return np.arange(count)
        try:
            from sklearn.cluster import AgglomerativeClustering
            kwargs = dict(n_clusters=None, distance_threshold=threshold, linkage="average")
            try:
                clusterer = AgglomerativeClustering(metric="cosine", **kwargs)
            except TypeError:  # scikit-learn before 1.2 called this argument affinity.
                clusterer = AgglomerativeClustering(affinity="cosine", **kwargs)
            return clusterer.fit_predict(np.asarray(embeddings, dtype=np.float32))
        except (ImportError, ValueError, MemoryError, RuntimeError) as exc:
            self._warn(f"Clustering was unavailable; images will remain in Others. Details: {exc}")
            return np.arange(count)

    def process_images(self, input_paths, output_folder, confidence_threshold=0.25,
                       cluster_distance_threshold=0.35, progress_callback=None,
                       cancel_event=None, batch_size=None, source_roots=None,
                       skip_similar=False, device=None):
        """Copy new images, preserving all previous output and manual assignments.

        Errors for individual files are reported and scanning continues. Fatal setup
        errors raise a clear exception. Cancellation keeps completed copies/cache.
        Progress counts checked inputs; copying/clustering have descriptive stages.
        """
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("A scan is already running.")
        started = time.monotonic()
        self._run_warnings = []
        stats = dict(total_scanned=0, processed=0, duplicates_skipped=0, similar_skipped=0,
                     unique_labeled=0, main_sorted=0, others_count=0, already_sorted=0,
                     cache_hits=0, embeddings_computed=0, failed=0, cancelled=False,
                     elapsed_seconds=0.0, errors=[], warnings=self._run_warnings,
                     discovered_clusters={})
        output = None
        failed_paths = set()

        def progress(message):
            if progress_callback:
                elapsed = time.monotonic() - started
                done, total = stats["processed"], stats["total_scanned"]
                suffix = f" | {elapsed:.0f}s elapsed"
                if done and done < total:
                    rate = done / max(elapsed, 0.01)
                    suffix += f" | {rate:.1f} files/s | ~{(total-done)/rate:.0f}s to check remaining files"
                try:
                    progress_callback(done, total, message + suffix)
                except Exception:
                    self.logger.exception("Progress callback failed")

        def error(path, stage, exc):
            stats["errors"].append({"path": str(path), "stage": stage, "error": str(exc)})
            failed_paths.add(str(path))
            stats["failed"] = len(failed_paths)
            self.logger.warning("%s failed for %s: %s", stage, path, exc)

        try:
            if not np.isfinite(confidence_threshold) or not -1 <= confidence_threshold <= 1:
                raise ValueError("Category threshold must be between -1 and 1.")
            if not np.isfinite(cluster_distance_threshold) or not 0 < cluster_distance_threshold <= 2:
                raise ValueError("Clustering distance must be greater than 0 and at most 2.")
            # The same selected path appears at most once; distinct identical files remain inputs.
            paths = list(dict.fromkeys(os.path.abspath(os.path.expanduser(str(p))) for p in input_paths))
            stats["total_scanned"] = len(paths)
            output = self.validate_paths(paths, output_folder, source_roots)
            if batch_size is not None:
                if not 1 <= int(batch_size) <= 128:
                    raise ValueError("Batch size must be between 1 and 128.")
                self.batch_size = int(batch_size)
            _cancelled(cancel_event)
            if not paths:
                self._warn("No supported images were selected.")
                return stats
            progress("Loading model; the first load may download pretrained weights")
            self.load_model(device)
            _cancelled(cancel_event)
            names, text_matrix = self.get_text_embeddings()
            output.mkdir(parents=True, exist_ok=True)
            seen_hashes, kept_embeddings, others = set(), [], []
            with self._connect() as db, ThreadPoolExecutor(max_workers=2) as loader:
                def save_copy(item, parts, is_other=False):
                    _cancelled(cancel_event)
                    try:
                        if self._fingerprint(item["path"]) != item["fingerprint"]:
                            raise OSError("Source image changed during the scan; please scan it again.")
                        directory = self._subdirectory(output, parts)
                        destination = self._copy_verified(item["path"], directory, item["hash"], cancel_event)
                        self._record_output(db, output, item["hash"], destination)
                        stats["others_count" if is_other else "main_sorted"] += 1
                    except (OSError, ValueError) as exc:
                        error(item["path"], "copy", exc)

                def accept(item):
                    _cancelled(cancel_event)
                    embedding = item["embedding"]
                    if skip_similar and kept_embeddings:
                        similarity = np.asarray(kept_embeddings) @ embedding
                        if float(np.max(similarity)) > 0.985:
                            stats["similar_skipped"] += 1
                            return
                    if skip_similar:
                        kept_embeddings.append(embedding)
                    if names:
                        scores = text_matrix @ embedding
                        best = int(np.argmax(scores))
                        if float(scores[best]) >= confidence_threshold:
                            save_copy(item, [names[best]])
                            return
                    others.append(item)

                offset = 0
                while offset < len(paths):
                    _cancelled(cancel_event)
                    chunk = paths[offset:offset + self.batch_size]
                    offset += len(chunk)
                    entries, pending = [], []
                    for path in chunk:
                        _cancelled(cancel_event)
                        progress(f"Checking {Path(path).name}")
                        try:
                            p = Path(path)
                            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
                                raise OSError("Not a supported regular image file (or a symbolic link).")
                            fingerprint = self._fingerprint(path)
                            digest = self.get_file_hash(path, cancel_event)
                            if self._fingerprint(path) != fingerprint:
                                raise OSError("Source changed while hashing; please scan it again.")
                            if digest in seen_hashes:
                                stats["duplicates_skipped"] += 1
                                stats["processed"] += 1
                                continue
                            seen_hashes.add(digest)
                            existing = self._existing_output(db, output, digest, cancel_event)
                            if existing is not None:
                                stats["already_sorted"] += 1
                                stats["processed"] += 1
                                if skip_similar:
                                    previous = self._cached_embedding(db, digest)
                                    if previous is not None:
                                        kept_embeddings.append(previous)
                                continue
                            emb = self._cached_embedding(db, digest)
                            item = {"path": path, "hash": digest, "fingerprint": fingerprint, "embedding": emb}
                            entries.append(item)
                            if emb is None:
                                pending.append(item)
                            else:
                                stats["cache_hits"] += 1
                        except (OSError, ValueError) as exc:
                            error(path, "read", exc)
                            stats["processed"] += 1
                    # Decode in bounded parallel batches; each Pillow file is closed by its worker.
                    futures = [(item, loader.submit(self._prepare_image, item["path"])) for item in pending]
                    good_items, tensors = [], []
                    for item, future in futures:
                        _cancelled(cancel_event)
                        try:
                            tensor = future.result()
                            if self._fingerprint(item["path"]) != item["fingerprint"]:
                                raise OSError("Source changed while decoding; please scan it again.")
                            good_items.append(item)
                            tensors.append(tensor)
                        except Exception as exc:
                            error(item["path"], "decode", exc)
                    if tensors:
                        progress(f"Encoding {len(tensors)} images on {self.device.upper()}")
                        vectors = self._encode_adaptive(tensors, cancel_event)
                        for item, embedding in zip(good_items, vectors):
                            item["embedding"] = embedding
                            self._save_embedding(db, item["hash"], embedding)
                            stats["embeddings_computed"] += 1
                    for item in entries:
                        _cancelled(cancel_event)
                        if item["embedding"] is not None:
                            accept(item)
                        stats["processed"] += 1
                    # Release CPU preprocessing tensors before preparing the next batch.
                    del futures, tensors, good_items, entries, pending
                    progress("Checking and sorting images")
                _cancelled(cancel_event)
                if others:
                    progress(f"Grouping {len(others)} new unclassified images")
                    labels = self._cluster_labels([item["embedding"] for item in others], cluster_distance_threshold)
                    _cancelled(cancel_event)
                    counts = {}
                    for label in labels:
                        counts[int(label)] = counts.get(int(label), 0) + 1
                    others_dir = self._subdirectory(output, ["Others"])
                    used = set()
                    if others_dir.exists():
                        for p in others_dir.iterdir():
                            match = re.fullmatch(r"cluster_(\d+)", p.name)
                            if match:
                                used.add(int(match.group(1)))
                    next_id = max(used, default=0) + 1
                    cluster_names = {}
                    for label, count in sorted(counts.items()):
                        if count >= 2:
                            cluster_names[label] = f"cluster_{next_id}"
                            next_id += 1
                    for item, label in zip(others, labels):
                        name = cluster_names.get(int(label))
                        save_copy(item, ["Others", name] if name else ["Others"], is_other=True)
            self.logger.info("Scan completed: %s", {k: v for k, v in stats.items()
                                                   if k not in ("errors", "discovered_clusters")})
        except ScanCancelled:
            stats["cancelled"] = True
            self.logger.info("Scan cancelled; completed copies and embeddings retained")
        except Exception as exc:
            stats["fatal_error"] = str(exc)
            self.logger.exception("Scan failed")
            raise
        finally:
            stats["unique_labeled"] = stats["main_sorted"] + stats["others_count"] + stats["already_sorted"]
            stats["elapsed_seconds"] = round(time.monotonic() - started, 3)
            if output is not None:
                try:
                    stats["discovered_clusters"] = self.get_discovered_clusters(output)
                except (OSError, ValueError) as exc:
                    self._warn(f"Could not refresh the output gallery: {exc}")
            try:
                _atomic_json(self.report_path, stats)
            except OSError as exc:
                self._warn(f"Could not save the scan report: {exc}")
            self._run_lock.release()
            progress("Cancelled safely" if stats["cancelled"] else
                     "Scan failed; see details" if "fatal_error" in stats else "Scan complete")
        return stats

    @staticmethod
    def get_category_images(output_folder, category_name):
        directory = ImageSorterEngine._subdirectory(output_folder, [category_name])
        if not directory.is_dir():
            return []
        return [str(p) for p in sorted(directory.iterdir(), key=lambda p: p.name.lower())
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in VALID_EXTENSIONS]

    @staticmethod
    def get_discovered_clusters(output_folder):
        directory = ImageSorterEngine._subdirectory(output_folder, ["Others"])
        if not directory.is_dir():
            return {}
        groups = {}
        for p in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not p.is_symlink() and p.is_dir() and re.fullmatch(r"cluster_\d+", p.name):
                images = ImageSorterEngine.get_category_images(directory, p.name)
                if images:
                    groups[p.name] = images
        loose = ImageSorterEngine.get_category_images(output_folder, "Others")
        if loose:
            groups[UNCATEGORIZED] = loose
        return groups

    @staticmethod
    def get_output_categories(output_folder):
        root = Path(output_folder).resolve()
        if not root.is_dir():
            return []
        return [p.name for p in sorted(root.iterdir(), key=lambda p: p.name.lower())
                if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")]

    def move_images_to_category(self, image_paths, output_folder, target_category, cancel_event=None):
        """Move output copies only. Update the index so reruns keep manual choices."""
        if self._run_lock.locked():
            raise RuntimeError("Wait for the current scan to finish before moving images.")
        target = sanitize_name(target_category)
        if target not in self.categories:
            raise ValueError("Choose an existing main category.")
        output = self.validate_paths([], output_folder)
        directory = self._subdirectory(output, [target])
        sources = list(dict.fromkeys(str(Path(p).absolute()) for p in image_paths))
        for source in sources:
            if Path(source).is_symlink() or not _inside(source, output):
                raise ValueError("Only image copies inside the output folder may be moved.")
        moved, self.last_move_errors = [], []
        with self._connect() as db:
            for source in sources:
                _cancelled(cancel_event)
                p = Path(source)
                if p.parent.resolve() == directory.resolve():
                    continue
                destination = None
                try:
                    if not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
                        raise OSError("The selected output image no longer exists or is unsupported.")
                    digest = self.get_file_hash(p, cancel_event)
                    destination = self._copy_verified(p, directory, digest, cancel_event)
                    old_rel = p.resolve().relative_to(output).as_posix()
                    db.execute("DELETE FROM outputs WHERE output_root=? AND relative_path=?",
                               (self._output_key(output), old_rel))
                    self._record_output(db, output, digest, destination)
                    p.unlink()  # The verified destination and its index are durable first.
                    moved.append(str(destination))
                    self.logger.info("Moved output copy %s -> %s", p, destination)
                    if p.parent.parent == output / "Others" and re.fullmatch(r"cluster_\d+", p.parent.name):
                        try:
                            p.parent.rmdir()  # Only remove this empty cluster, never a tree.
                        except OSError:
                            pass
                except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                    self.last_move_errors.append({"path": source, "stage": "move", "error": str(exc)})
                    self.logger.warning("Move failed for %s: %s", source, exc)
        return moved

    def promote_cluster(self, output_folder, cluster_name, new_category_name, description="", cancel_event=None):
        _cancelled(cancel_event)
        if not re.fullmatch(r"cluster_\d+", cluster_name or ""):
            raise ValueError("Select a numbered cluster to promote.")
        output = self.validate_paths([], output_folder)
        cluster = self._subdirectory(output, ["Others", cluster_name])
        images = self.get_category_images(cluster.parent, cluster_name)
        if not images:
            raise ValueError("This cluster has no images left to promote.")
        clean = sanitize_name(new_category_name)
        self.add_category(clean, description or self.categories.get(clean, ""))
        self.move_images_to_category(images, output, clean, cancel_event)
        if self.last_move_errors:
            raise RuntimeError("Some cluster images could not be moved. Completed moves are kept. "
                               "Refresh the gallery and retry the remaining images; see sorter.log.")
        return clean

    def close(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
