# Smart Offline Image Sorter — V1.1

This version improves the reliability and performance of your original two-file application. It keeps the Tkinter interface, the OpenCLIP model, category folders, automatic clustering, and manual review workflow.

The two application files are **`app.py`** and **`engine.py`**. This guide explains installation, operation, changes, persistence, and the practical limits of the release.

## 1. Replace the files and run

1. Keep a backup of your old `app.py` and `engine.py`.
2. Put the new `app.py` and `engine.py` together in your existing project folder.
3. Keep your existing virtual environment. You do not need a new environment or additional pip packages for these changes.
4. Keep `categories.json` beside the two Python files if you want to retain your existing category names and descriptions. The original program used its working directory; V1.1 consistently uses the folder containing `engine.py`.
5. Run the application using the Python interpreter in your existing virtual environment.

If your environment is named `venv` and is inside the project folder, run this from PowerShell in that folder:

```powershell
.\venv\Scripts\python.exe .\app.py
```

If your environment is named `.venv`, use:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

If your environment is already activated, the usual command still works:

```bash
python app.py
```

The project folder must be writable because the application saves its category configuration, cache, reports, and logs there.

### Recommended first run on your RTX 3050 with 4 GB VRAM

| Setting | Starting value |
| --- | --- |
| Device | Automatic |
| Batch size | 16 |
| Match strictness | 0.25 |
| Also skip very similar images | Unchecked |
| Input | Your image folder; subfolders are included |
| Output | `sorted_output_v11` or another new, separate output folder for the first V1.1 run |

Batch size 16 is a starting point, not a guarantee about available GPU memory. The engine reduces image batches after CUDA out-of-memory errors. CPU mode is also available; a batch size of 4 is a conservative manual starting point for a computer with limited system memory.

The **4 GB on the RTX 3050 is GPU memory (VRAM)**. It is separate from your computer's system RAM.

### First-use model download

V1.1 uses the same model configuration as the original application:

- Architecture: `ViT-B-32`.
- Pretrained weights: `laion2b_s34b_b79k`.

The model loads when the first scan begins. If its weights are already cached for that user account and environment, OpenCLIP can use the cached copy. Otherwise, the first use needs an internet connection to download them. Image processing runs locally; the application does not send your photographs to an inference API.

## 2. Dependencies

**Additional pip packages introduced by V1.1: zero.**

The existing application dependencies remain:

| Installed package | Used for |
| --- | --- |
| `torch` | CPU/CUDA model inference, batching, and mixed precision |
| `open_clip_torch` | OpenCLIP model, tokenizer, and preprocessing |
| `numpy` | Embeddings and similarity calculations |
| `Pillow` | Image reading, orientation handling, and previews |
| `scikit-learn` | Agglomerative clustering |
| `torchvision` | OpenCLIP preprocessing dependency |

New infrastructure uses Python's standard library: `sqlite3`, `queue`, `threading`, `concurrent.futures`, `logging`, `pathlib`, and related modules. SQLite does not need a separate database server or pip installation.

Tkinter still needs to be available in your Python installation, as it did in the original version. This release does not change or reinstall your NVIDIA driver, CUDA-capable PyTorch build, or virtual environment.

## 3. What changed

| Improvement | Where | Behavior in V1.1 |
| --- | --- | --- |
| Preserve output folders | `engine.py` | Scanning no longer deletes or recreates the output tree. |
| Preserve original images | `engine.py` | Sorting creates copies; manual reassignment is restricted to output copies. |
| Validate input/output paths | `engine.py` | Rejects dangerous overlap and unsafe output subfolders; recursive discovery excludes the chosen output subtree. |
| Verify copied bytes | `engine.py` | Stages a temporary copy, checks the streamed source bytes against the scanned SHA-256, then installs the complete copy under an unused filename. |
| Prevent overwrites | `engine.py` | Name collisions receive numbered suffixes. Existing output images remain intact. |
| Track prior output | `engine.py` | Repeated scans recognize valid copies created by V1.1 and preserve assignments made inside the app. |
| Cache image embeddings | `engine.py` | SQLite stores embeddings by content hash and model/preprocessing identity. |
| Batch inference | `engine.py` | Several images are sent through the model together instead of one model call per image. |
| CUDA mixed precision | `engine.py` | Uses FP16 autocast for CUDA inference, with normalized FP32 embeddings for storage and comparisons. |
| GPU memory recovery | `engine.py` | Reduces failed image batches; a single-image CUDA memory failure can fall back to CPU. |
| Parallel image decoding | `engine.py` | Two bounded loader workers prepare images, closing image files after use. |
| Recursive discovery | Both files | Folder selection includes supported files in subfolders and refreshes that list before each scan. |
| Fix cluster promotion | `app.py` | A valid category name now reaches the promotion operation instead of hitting the original unconditional `return`. |
| Main-thread Tkinter updates | `app.py` | Workers send plain events through a queue. Tk widgets and variables are accessed on the main thread. |
| Safe cancellation | Both files | Cancellation is cooperative. Completed work remains available; unfinished work can be handled by rerunning the selection. |
| Better errors and reports | Both files | Per-file problems, warnings, fatal errors, and progress are visible in the interface and local diagnostics. |
| Responsive startup | Both files | The interface opens before the AI model is loaded. |
| Bounded galleries | `app.py` | Galleries show at most 60 images per page, with selectable previews and double-click enlargement. |
| Orientation handling | Both files | EXIF orientation is applied for model input and previews; original file bytes are preserved in output copies. |
| Safer visual-duplicate default | Both files | Exact duplicates are skipped; CLIP-based similarity skipping is optional and starts disabled. |
| Clustering compatibility and limit | `engine.py` | Supports old/new scikit-learn parameter names and avoids attempting unrestricted large hierarchical clustering. |

The classification model and its basic category decision remain the same. These changes primarily improve safety, repeat-scan efficiency, hardware use, and usability; they do not establish a new measured classification-accuracy score.

## 4. Normal workflow

### A. Manage categories

The left panel lists the saved categories. Enter a folder name and an optional visual hint, then select **Save Category**. Saving an existing category updates its description.

Names are converted to lowercase and spaces or hyphens become underscores. Unsafe paths, reserved Windows names, and the special `Others` name are rejected. Category names must contain usable letters or numbers.

Removing a category stops it from participating in later classification. It does not delete the category's output folder or its images. Existing output folders remain available in the browsing dropdown.

The original seven default categories are supplied only when there is no existing `categories.json`. An existing empty category dictionary is allowed; images then go through the unclassified-image workflow.

### B. Select input and output

**Select Folder** searches recursively. **Select Files** lets you choose specific images.

Supported extensions are `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, and `.tiff`, case-insensitively. For formats containing multiple frames or pages, this version uses the image opened at the initial frame; it does not split frames into separate photographs.

Recursive discovery skips symbolic links, the selected output subtree, and directories named `venv`, `.venv`, `.git`, or `__pycache__`. The input folder cannot equal the output folder or sit inside it. A separate input/output arrangement is easiest to understand. An output subfolder inside the input tree is allowed and excluded from discovery.

### C. Scan and sort

Select **START SCAN & SORT**. The interface disables settings, category changes, and file mutations while a job runs, so it cannot change underneath the worker.

For a selected folder, the program refreshes the file list first, so newly added photographs are included on subsequent scans.

The scan then:

1. Validates paths and loads the model when necessary.
2. Hashes each input file with SHA-256 and detects exact duplicates.
3. Checks whether a valid output copy is already recorded for that file's content.
4. Reuses an embedding from the persistent cache when possible.
5. Decodes and encodes remaining images in bounded batches.
6. Compares image embeddings with category-description embeddings.
7. Copies sufficiently matching images to their category folders.
8. Groups the remaining new images and copies them into `Others` or numbered clusters.
9. Saves the scan report and refreshes the galleries.

### D. Review and correct

The **Others & Clusters** tab shows numbered clusters and loose unclassified images. Check images on the current page, choose an existing category, and select **Move Checked**.

To promote a whole numbered cluster, enter its new category name and optional visual hint, then select **Rename Cluster & Add Category**. This moves the cluster's output copies and saves the category for future classification.

The **Browse Sorted Categories** tab lets you inspect and reassign images in category folders. It shows direct image children of the selected folder. Numbered clusters under `Others` are reviewed through the first tab.

Each gallery shows up to 60 images per page. **Select page** and **Clear** apply to the current page. Changing pages or refreshing the gallery clears the current checkbox selection. Double-click an image to open a larger preview.

Manual corrections update the saved output location. They do not train the AI or save labeled examples for learning in this release.

## 5. Classification and duplicate behavior

### Category scores

The existing single-description approach is preserved. Each category's text is encoded as a prompt beginning with `a photo of`. The highest cosine similarity wins if it meets the selected threshold; otherwise the image is unclassified.

The default threshold is `0.25`, and the UI slider spans `0.18` to `0.34`. A similarity of `0.25` is not a 25% probability or calibrated confidence score.

Text embeddings are cached in memory and invalidated when categories change. There is no new prompt ensemble, confidence-margin classifier, or feedback-learning model in V1.1.

### Exact duplicates

SHA-256 identifies byte-identical input files regardless of their names. Repeated selection of the exact same path is normalized to one input. Separate files with identical bytes are reported as exact duplicates.

Skipping a duplicate means avoiding an extra output copy. It does not delete the original input.

### Optional similar-image skipping

The original CLIP similarity rule, greater than `0.985`, is available through **Also skip very similar images**. It starts unchecked because semantic similarity can confuse different photographs of similar subjects.

When enabled, the engine keeps the first accepted representative and skips sufficiently similar later images. It does not choose the sharpest or highest-resolution copy, perform perceptual hashing, or verify photographic identity. Originals remain available, but a skipped image may be missing from the sorted output.

## 6. Incremental scans and the cache

### What is remembered

The SQLite database stores two kinds of information:

- **Embedding cache:** content hash, model identity, dimension, and normalized embedding.
- **Output tracking:** output-root identity, source content hash, and the current relative path of its output copy.

The cache identity includes the model name, pretrained-weight setting, installed OpenCLIP version, and this application's preprocessing revision. Category text changes do not invalidate image embeddings.

The engine rechecks file content instead of trusting only names or modification times. That costs disk I/O, but avoids using a cached embedding for changed file bytes. A cached scan still performs hashing, bookkeeping, and output verification; it is not an instantaneous operation.

### What a repeated scan does

If a valid tracked copy already exists, the scan counts it as **Already in output** and leaves it in place. This includes images manually reassigned or cluster-promoted through V1.1.

If a source changed, or the tracked output copy is missing or has changed, the engine can create a new verified copy. Existing unrelated files are preserved, and filename suffixes resolve collisions.

When everything is already sorted, **Cached embeddings** may be zero because output tracking avoids the embedding lookup entirely. That is expected; the work was skipped even earlier.

### Changes to categories and thresholds

Preserving existing output assignments is deliberate. Adding a category, changing its description, or adjusting the threshold does not automatically move every previously sorted image again.

To try a complete new classification while retaining the old results, select a new output folder and scan the same source images. The image embeddings can still be reused from the cache.

### Old output and changes outside the app

Output made by the original version does not have V1.1 tracking records. It is preserved, but V1.1 may create additional numbered copies when first scanning into that folder. For a clean transition, use a new output folder on the first V1.1 run.

Moving output files manually in File Explorer is not automatically tracked. If a recorded path disappears, a later scan may create another output copy. Reassign images inside the application when you want their locations remembered.

Deleting or renaming `embeddings.db` resets both the cache and output tracking. It does not delete photographs, but a later scan can create additional copies because that history is gone.

## 7. Automatic clustering

V1.1 retains agglomerative clustering with cosine distance, average linkage, and the original default distance threshold of `0.35`.

- Groups with at least two new unclassified images get numbered cluster folders.
- Singletons stay directly inside `Others`.
- Existing clusters and their manually reviewed contents are preserved.
- New cluster numbers continue after existing numbers, avoiding folder reuse.
- Only the new unclassified images in the current scan are clustered together. Existing clusters are not merged or recomputed automatically.

The default guard is **2,000 new unclassified images per clustering call**. Above that, images are copied directly into `Others` and a warning is reported. This bounds the most expensive clustering operation; it does not make hierarchical clustering suitable for unlimited libraries. Smaller selections can still create useful clusters.

If the clustering library cannot be used, the engine reports the problem and retains the images in `Others` rather than losing the sorting work. The interface shows a notice count when warnings are present.

## 8. Cancellation, recovery, and error handling

**Cancel** requests a safe stop. Cancellation is checked between supported processing steps and during copied-file chunks. A running model call, image decoder, download, or clustering call may need to finish before it can stop.

Completed output copies and committed cache records remain available. Temporary unfinished copies are cleaned up during normal exception/cancellation handling. Source images are not deleted.

For reassignment and cluster promotion, completed moves remain completed. Cancellation does not roll them back. The galleries refresh to show the resulting state.

If you close the window during work, the application asks whether to stop and waits for the worker before destroying Tkinter resources. It does not attempt to kill a running GPU kernel or download thread.

To continue after cancellation or interruption, select the same source and output and run the scan again. Valid completed output is recognized and cached embeddings are reused. This is rerun-based recovery; the application does not persist the entire UI session or resume an exact suspended instruction.

A power failure or forced process termination is different from pressing Cancel. If it happens after a copy is finalized but before its output-index record is committed, the complete copy can remain untracked and a later scan may create another copy. An abrupt termination can also leave a temporary staging file. V1.1 does not provide a single transaction covering both the filesystem and SQLite, or a complete undo/crash-recovery system. Run one sorter instance against a project/output folder at a time.

Unreadable, deleted, or unsupported individual inputs appear in the failed-file report while other files continue where possible. Fatal setup problems stop the job with a visible message. Controls become available again after the worker finishes.

The **Details / Errors / Log** button provides file paths, stages, error messages, warnings, and a bounded view of recent log content. It is also useful if CUDA falls back to CPU or clustering is skipped.

## 9. Files created automatically

| File or folder | Purpose |
| --- | --- |
| `categories.json` | Saved category names and descriptions; existing compatible contents are preserved. |
| `embeddings.db` | SQLite embedding cache and output-location tracking. |
| `last_scan_report.json` | Latest scan counts, warnings, errors, and output-group information. |
| `sorter.log` | Diagnostic log; rotated with up to two backup files. |
| Selected output folder | Sorted image copies, `Others`, and numbered clusters. |

These are application data, not extra Python source files. Category/report writes use temporary files followed by replacement to reduce the chance of leaving half-written JSON after an ordinary failure.

The database and logs live beside `engine.py`. Model weights are managed separately by OpenCLIP's normal cache. Copying only the two source files to a different computer does not bundle the model weights or virtual environment.

## 10. Troubleshooting

| Symptom | Meaning and action |
| --- | --- |
| Missing PyTorch/OpenCLIP or a binary-import error | Run with the existing working venv interpreter. Keep the original compatible package set; do not randomly upgrade one library independently. |
| CUDA selected but unavailable | Choose Automatic or CPU. CUDA requires a compatible NVIDIA driver and CUDA-capable PyTorch installation. |
| Model cannot load on first scan | Check that the pretrained weights are cached or allow their initial download. The error message includes the underlying reason. |
| Out-of-memory notice | The engine reduces the image batch or falls back to CPU where supported. You can manually select a smaller starting batch for later scans. |
| `categories.json` cannot be read | The original file is preserved. Correct its JSON/name format or keep a backup and rename it so defaults can be created. |
| Cache/index cannot open | Close other sorter instances. Check folder permissions. If the database is damaged, keep a backup before renaming it; output tracking will reset. |
| No new files copied on a repeat scan | Check **Already in output**. The incremental check may have recognized all existing copies. |
| Newly added category does not reorganize old output | Existing assignments are preserved. Use a new output folder to compare a fresh classification. |
| Large collection remains in `Others` | Check notices. The clustering-size guard may have been reached. |
| Cancel seems slow | The current non-interruptible model/download/decoder/clustering operation is finishing. The GUI remains available to display its state. |
| Duplicate-looking files remain | Only exact duplicates are skipped by default. Similar-image skipping is optional and can confuse distinct photos. |

## 11. Scope and known limitations

This is an incremental V1.1 release. It does not add fine-tuning, learning from corrections, multi-prompt classification, natural-language search, quality ranking, perceptual-hash duplicate verification, automatic semantic cluster names, hierarchy, a complete undo system, or executable packaging.

The optional CLIP similarity comparison and the original hierarchical clustering approach still have scaling limits. Pagination bounds displayed widgets, but this version does not implement a full disk-backed thumbnail index or a large-library search database.

CPU and CUDA inference can differ slightly numerically, particularly with CUDA mixed precision. This release is not an accuracy benchmark and does not promise that every classification or cluster is correct.

Testing reduces known defects; it cannot guarantee an error-free run on every Windows/Python/driver/package combination. The exact laptop, available RAM/VRAM, installed NVIDIA driver, permissions, and cached model files still influence startup and runtime behavior.

## 12. Validation for this delivery

**65 checks passed with no failures or skips**, plus Python syntax compilation and visual inspection of the actual interface.

| Validation group | Passed | What was exercised |
| --- | ---: | --- |
| Engine regression checks | 50 | Real file operations and SQLite persistence with deterministic model responses; safety boundaries, duplicate handling, batching, cache reuse, restart behavior, manual reassignment, cluster promotion, cancellation, corrupt files, and failure cleanup. |
| Live Tkinter workflow checks | 11 | Actual Tk widgets with the file/SQLite engine; scanning, controls, worker failures, cancellation, promotion, paginated/corrupt previews, closing during work, and cancelled moves/promotions. |
| Actual CPU OpenCLIP integration checks | 3 | Real PyTorch/OpenCLIP execution using the pretrained model, beyond mocked model responses. |
| Actual GUI plus model integration | 1 | Real model inference from the GUI's background worker, duplicate skipping, output creation, and UI updates without callback errors. |

The test environment was Linux with Python 3.12.14, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, OpenCLIP 2.30.0, NumPy 2.5.4, Pillow 13, scikit-learn 1.8, and Tk 9.0.4. These are the versions used for validation, not instructions to replace the versions in your already-working environment.

CUDA out-of-memory recovery was tested by deliberately simulating failures. An actual NVIDIA GPU was not available for this test run. The exact Windows laptop, RTX 3050 driver, CUDA build, and 4 GB VRAM behavior were not directly tested here. No claim of universal zero-runtime-error compatibility is made.

The delivered application contains **795 lines in `app.py` and 902 lines in `engine.py`, 1,697 lines total**, including comments and blank lines. This is above the earlier planning estimate because the implementation includes the safeguards, diagnostic handling, cancellation integration, and bounded gallery behavior described above.
