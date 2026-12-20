import os
import sys
import shutil
import subprocess
import numpy as np
from PIL import Image


def check_dependencies():
    """
    Check that required packages are installed.
    If something is missing, print a clear message and exit.
    """
    required_packages = {
        'torch': 'torch',
        'torchvision': 'torchvision',
        'segmentation_models_pytorch': 'segmentation-models-pytorch',
        'albumentations': 'albumentations',
        'cv2': 'opencv-python',
        'PIL': 'Pillow',
        'numpy': 'numpy'
    }

    missing_packages = []
    for import_name, pip_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(pip_name)

    if missing_packages:
        print("\n[ERROR] The following required packages are missing:\n")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        print(
            "\nPlease install them using:\n"
            f"  pip install {' '.join(missing_packages)}\n"
        )
        sys.exit(1)


def get_directory_size(path: str) -> int:
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
    return total_size


def run_model(
    input_dir: str,
    weights: str,
    threshold: float,
    size: int,
    stride: int,
    use_tta: bool = False,
    zero_black: bool = False,
) -> bool:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    if weights == "teeth_model_weights.pth":
        temp_dir = os.path.join(script_dir, "temp_teeth_model")
        weights_path = os.path.join(project_root, "weights&results", "teeth_model_weights.pth")
    else:
        temp_dir = os.path.join(script_dir, "temp_gingivitis_model")
        weights_path = os.path.join(project_root, "weights&results", "gingivitis_model_weights.pth")

    os.makedirs(temp_dir, exist_ok=True)
    model_script = os.path.join(project_root, "tools", "run_model.py")

    cmd = [
        sys.executable,
        model_script,
        "--weights", weights_path,
        "--input", input_dir,
        "--output", temp_dir,
        "--crop-size", str(size),
        "--stride", str(stride),
        "--threshold", str(threshold),
    ]
    if use_tta:
        cmd.append("--tta")
    if zero_black:
        cmd.append("--zero-black")

    try:
        model_name = weights.replace("_weights.pth", "").replace("_model", "")
        print(f"\n[INFO] Running {model_name} model:")
        print("       " + " ".join(cmd))
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Error running model with weights {weights}:")
        print(e.stderr)
        return False
    except Exception as e:
        print(f"\n[ERROR] Unexpected error while running model: {str(e)}")
        return False


def run_get_relevant(original_input_dir: str) -> bool:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(script_dir, "temp_teeth_model")

    project_root = os.path.dirname(script_dir)
    get_relevant_script = os.path.join(project_root, "tools", "get_relevant.py")

    cmd = [
        sys.executable,
        get_relevant_script,
        original_input_dir,
        temp_dir,
        script_dir
    ]

    try:
        print("\n[INFO] Running get_relevant.py:")
        print("       " + " ".join(cmd))
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)

        old_dir = os.path.join(script_dir, "relevant_images")
        new_dir = os.path.join(script_dir, "temp_relevant_images")

        if os.path.exists(old_dir):
            if os.path.exists(new_dir):
                shutil.rmtree(new_dir)
            os.rename(old_dir, new_dir)
            print("[INFO] Renamed 'relevant_images' to 'temp_relevant_images'")

        return True
    except subprocess.CalledProcessError as e:
        print("\n[ERROR] Error running get_relevant.py:")
        print(e.stderr)
        return False
    except Exception as e:
        print(f"\n[ERROR] Unexpected error in get_relevant: {str(e)}")
        return False
def run_postprocess_black_pixels(relevant_images_dir: str, masks_dir: str) -> str:
    """
    Run postprocessing: blacken out all mask pixels where the relevant image is black.
    Ensures every mask from masks_dir exists in out_dir (copies unchanged if skipped).
    Returns out_dir.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    postprocess_script = os.path.join(project_root, "tools", "postprocess_black_pixels.py")
    out_dir = os.path.join(script_dir, "temp_gingivitis_model_post")

    cmd = [
        sys.executable,
        postprocess_script,
        "--images_dir", relevant_images_dir,
        "--masks_dir", masks_dir,
        "--out_dir", out_dir,
        "--thr", "3",
    ]

    try:
        print("\n[INFO] Running postprocess_black_pixels.py:")
        print("       " + " ".join(cmd))
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print("\n[ERROR] Error running postprocess_black_pixels.py:")
        print(e.stderr)
        return None

    # ---- Backfill: copy any masks that postprocess skipped ----
    os.makedirs(out_dir, exist_ok=True)

    src_masks = [f for f in os.listdir(masks_dir) if f.lower().endswith(".png")]
    copied = 0
    for f in src_masks:
        src = os.path.join(masks_dir, f)
        dst = os.path.join(out_dir, f)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1

    print(f"[INFO] Postprocess backfill: copied {copied} unchanged masks into {out_dir}")
    return out_dir


IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')


def _find_file_case_insensitive(directory: str, candidates: list[str]) -> str:
    """Return the first existing path matching any candidate filename (case-insensitive)."""
    if not os.path.isdir(directory):
        return None
    by_lower = {f.lower(): os.path.join(directory, f) for f in os.listdir(directory)}
    for name in candidates:
        match = by_lower.get(name.lower())
        if match is not None:
            return match
    return None


def _find_model_mask(masks_dir: str, img_file: str) -> str:
    stem = os.path.splitext(img_file)[0]
    return _find_file_case_insensitive(masks_dir, [
        stem + ".png",
        img_file + ".png",
        stem + ".jpg",
    ])


def create_final_results(images_dir: str, masks_dir: str) -> bool:
    """
    Create green-outline results (contours only) and save them in 'final_result/Results/'.
    """
    import cv2  # ensure opencv is available

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    final_results_dir = os.path.join(project_root, "final_result", "Results")
    os.makedirs(final_results_dir, exist_ok=True)

    try:
        image_files = [
            f for f in os.listdir(images_dir)
            if f.lower().endswith(IMAGE_EXTS)
        ]

        print(f"\n[INFO] Creating final results with green outline for {len(image_files)} images...")
        print(f"[INFO] Output folder: {final_results_dir}")

        for img_file in image_files:
            img_path = os.path.join(images_dir, img_file)
            mask_path = _find_model_mask(masks_dir, img_file)

            if mask_path is None:
                print(f"[WARN] No mask found for {img_file}, copying original")
                Image.open(img_path).save(os.path.join(final_results_dir, img_file))
                continue

            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")

            if img.size != mask.size:
                mask = mask.resize(img.size, Image.LANCZOS)

            img_array = np.array(img)
            mask_array = np.array(mask)

            _, binary_mask = cv2.threshold(mask_array, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            result = img_array.copy()
            cv2.drawContours(result, contours, -1, (0, 255, 0), thickness=3)

            Image.fromarray(result).save(os.path.join(final_results_dir, img_file))

        print(f"\n[INFO] Final results saved to: {final_results_dir}")
        return True

    except Exception as e:
        print(f"\n[ERROR] Failed to create final results: {str(e)}")
        return False


def create_comparison(images_dir: str, model_masks_dir: str, dentist_masks_dir: str) -> bool:
    """
    Compare model masks against dentist masks and save overlays + stats box to
    'final_result/Comparison/'.
      - Red:    intersection (model & dentist)
      - Orange: model only
      - Green:  dentist only
    """
    import cv2

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    comparison_dir = os.path.join(project_root, "final_result", "Comparison")
    os.makedirs(comparison_dir, exist_ok=True)

    try:
        image_files = [
            f for f in os.listdir(images_dir)
            if f.lower().endswith(IMAGE_EXTS)
        ]

        print(f"\n[INFO] Creating comparison images for {len(image_files)} images...")
        print(f"[INFO] Output folder: {comparison_dir}")

        for img_file in image_files:
            img_path = os.path.join(images_dir, img_file)
            model_mask_path = _find_model_mask(model_masks_dir, img_file)

            stem = os.path.splitext(img_file)[0]
            dentist_mask_path = _find_file_case_insensitive(
                dentist_masks_dir,
                [img_file] + [stem + ext for ext in IMAGE_EXTS],
            )

            if model_mask_path is None:
                print(f"[WARN] No model mask for {img_file}, skipping comparison")
                continue
            if dentist_mask_path is None:
                print(f"[WARN] No dentist mask for {img_file}, skipping comparison")
                continue

            img = Image.open(img_path).convert("RGB")
            model_mask = Image.open(model_mask_path).convert("L")
            dentist_mask = Image.open(dentist_mask_path).convert("L")

            if model_mask.size != img.size:
                model_mask = model_mask.resize(img.size, Image.LANCZOS)
            if dentist_mask.size != img.size:
                dentist_mask = dentist_mask.resize(img.size, Image.LANCZOS)

            img_arr = np.array(img, dtype=np.float32)
            _, model_bin = cv2.threshold(np.array(model_mask), 127, 255, cv2.THRESH_BINARY)
            _, dentist_bin = cv2.threshold(np.array(dentist_mask), 127, 255, cv2.THRESH_BINARY)

            model_bool = model_bin > 0
            dentist_bool = dentist_bin > 0

            intersection = model_bool & dentist_bool     # red
            model_only   = model_bool & ~dentist_bool    # orange
            dentist_only = dentist_bool & ~model_bool    # green

            alpha = 0.45
            red    = np.array([255,   0,   0], dtype=np.float32)
            orange = np.array([255, 140,   0], dtype=np.float32)
            green  = np.array([  0, 210,   0], dtype=np.float32)

            result = img_arr.copy()
            result[intersection] = (1 - alpha) * result[intersection] + alpha * red
            result[model_only]   = (1 - alpha) * result[model_only]   + alpha * orange
            result[dentist_only] = (1 - alpha) * result[dentist_only] + alpha * green
            result = np.clip(result, 0, 255).astype(np.uint8)

            total = int(intersection.sum() + model_only.sum() + dentist_only.sum())
            if total > 0:
                inter_pct   = intersection.sum() / total * 100
                model_pct   = model_only.sum()   / total * 100
                dentist_pct = dentist_only.sum() / total * 100
            else:
                inter_pct = model_pct = dentist_pct = 0.0

            H_img, W_img = result.shape[:2]
            font       = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.6, W_img / 2000)
            thickness  = max(1, int(font_scale * 2))
            lines = [
                (f"Intersection: {inter_pct:.1f}%",   (255,   0,   0)),
                (f"Model only:   {model_pct:.1f}%",   (255, 140,   0)),
                (f"Dentist only: {dentist_pct:.1f}%", (  0, 210,   0)),
            ]
            pad    = int(12 * font_scale)
            line_h = int(cv2.getTextSize("A", font, font_scale, thickness)[0][1] * 2.2)
            box_w  = max(cv2.getTextSize(t, font, font_scale, thickness)[0][0] for t, _ in lines) + pad * 2
            box_h  = line_h * len(lines) + pad
            margin = 20
            x0 = max(0, W_img - box_w - margin)
            y0 = margin

            overlay = result.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
            result = cv2.addWeighted(overlay, 0.6, result, 0.4, 0)

            # result is RGB (saved via PIL), so pass RGB directly
            for i, (text, rgb) in enumerate(lines):
                tx = x0 + pad
                ty = y0 + pad + line_h * i + line_h // 2
                cv2.putText(result, text, (tx, ty), font, font_scale, rgb, thickness, cv2.LINE_AA)

            Image.fromarray(result).save(os.path.join(comparison_dir, img_file))

        print(f"\n[INFO] Comparison images saved to: {comparison_dir}")
        return True

    except Exception as e:
        print(f"\n[ERROR] Failed to create comparison images: {str(e)}")
        return False



def cleanup_temp_directories():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dirs = [
        os.path.join(script_dir, "temp_teeth_model"),
        os.path.join(script_dir, "temp_relevant_images"),
        os.path.join(script_dir, "temp_gingivitis_model"),
        os.path.join(script_dir, "temp_gingivitis_model_post")

    ]

    try:
        for temp_dir in temp_dirs:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                print(f"[INFO] Deleted temporary directory: {temp_dir}")

        print("[INFO] Cleanup completed successfully")
        return True

    except Exception as e:
        print(f"[WARN] Could not clean up some temporary directories: {str(e)}")
        return False


def process_directory(path: str):
    if not os.path.isdir(path):
        print(f"\n[ERROR] '{path}' is not a valid directory.")
        sys.exit(1)

    print(f"\n[INFO] Using input directory: {path}")

    try:
        dir_size = get_directory_size(path)
        required_space = dir_size * 3

        current_drive = os.path.abspath(__file__).split(os.sep)[0] + os.sep
        free_space = shutil.disk_usage(current_drive).free

        if free_space < required_space:
            required_gb = required_space / (1024 ** 3)
            available_gb = free_space / (1024 ** 3)
            print(
                "\n[ERROR] Not enough space for the model to work!"
                f"\n        Required:  {required_gb:.2f} GB"
                f"\n        Available: {available_gb:.2f} GB\n"
            )
            sys.exit(1)
        else:
            print("[INFO] Disk space check passed.")

        images_dir = os.path.join(path, "Images")
        masks_dir = os.path.join(path, "Masks")
        if not os.path.isdir(images_dir):
            print(f"\n[ERROR] Expected an 'Images' subfolder inside '{path}'.")
            sys.exit(1)

        # 1) Run teeth model
        if not run_model(images_dir, "teeth_model_weights.pth", 0.5, 512, 256):
            print("\n[ERROR] Teeth model failed. Aborting.")
            sys.exit(1)

        # 2) Run get_relevant
        if not run_get_relevant(images_dir):
            print("\n[ERROR] get_relevant failed. Aborting.")
            sys.exit(1)

        # 3) Run gingivitis model on temp_relevant_images
        script_dir = os.path.dirname(os.path.abspath(__file__))
        temp_relevant_dir = os.path.join(script_dir, "temp_relevant_images")

        if not os.path.isdir(temp_relevant_dir):
            print(f"\n[ERROR] temp_relevant_images directory not found at {temp_relevant_dir}")
            sys.exit(1)

        if not run_model(
            temp_relevant_dir,
            "gingivitis_model_weights.pth",
            0.15,
            256,
            128,
            use_tta=True,
            zero_black=True,
        ):
            print("\n[ERROR] Gingivitis model failed. Aborting.")
            sys.exit(1)

        gingivitis_masks_dir = os.path.join(script_dir, "temp_gingivitis_model")
        post_masks_dir = run_postprocess_black_pixels(temp_relevant_dir, gingivitis_masks_dir)
        if post_masks_dir is None:
            print("\n[ERROR] Postprocessing failed. Aborting.")
            sys.exit(1)

        # 4) Create final overlays -> final_result/Results/
        if not create_final_results(images_dir, masks_dir=post_masks_dir):
            print("\n[ERROR] Failed to create final results. Aborting.")
            sys.exit(1)

        # 5) Create comparison overlays -> final_result/Comparison/ (if Masks/ exists)
        if os.path.isdir(masks_dir):
            if not create_comparison(images_dir, post_masks_dir, masks_dir):
                print("\n[ERROR] Failed to create comparison images. Aborting.")
                sys.exit(1)
        else:
            print(f"\n[WARN] No 'Masks' subfolder found at {masks_dir}; skipping comparison output.")

        # 5) Cleanup
        cleanup_temp_directories()
        print("\n[SUCCESS] Processing completed successfully!")

    except Exception as e:
        print(f"\n[ERROR] An unexpected error occurred: {str(e)}")
        sys.exit(1)


def main():
    print("[DEBUG] CWD:", os.getcwd())
    print("[DEBUG] argv:", sys.argv)

    check_dependencies()

    if len(sys.argv) >= 2:
        input_dir = sys.argv[1]
    else:
        input_dir = input("Enter the path of the directory with the images: ").strip()

    if not input_dir:
        print("[ERROR] No directory provided.")
        sys.exit(1)

    process_directory(input_dir)


if __name__ == "__main__":
    main()
