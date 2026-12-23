"""
This module contains the command-line interface (CLI) implementation for Segment Toolkit using Typer.
It registers subcommands such as mask-to-yolo, yolo-to-mask, mask-to-polygon, polygon-to-mask, split, and visualization tools.
It includes detailed argument verification to handle missing inputs and supply diagnostic error logs.
"""
"""
This module contains the command-line interface (CLI) for the Segment Toolkit. 
It provides a way for users to interact with the toolkit through the terminal, 
    allowing them to execute various commands and operations related to segmentation tasks.
The CLI is built using a framework that simplifies the creation of command-line applications, 
    making it easy to define commands, options, and arguments.
Commands include converting between binary masks and YOLO format labels, converting between masks and polygon labels, splitting datasets, and visualizing annotations. The CLI supports both single file operations and batch processing of directories.
Commands to run :
- `python -m segment_toolkit.cli mask-to-yolo --image path/to/image.jpg --mask path/to/mask.png --output-txt path/to/label.txt`
- `python -m segment_toolkit.cli yolo-to-mask --label path/to/label.txt --output-mask path/to/mask.png`
- `python -m segment_toolkit.cli mask-to-polygon --image path/to/image.jpg --mask path/to/mask.png --output-txt path/to/polygon_label.txt`
- `python -m segment_toolkit.cli polygon-to-mask --label path/to/polygon_label.txt --output-mask path/to/mask.png`
- `python -m segment_toolkit.cli split --images path/to/images/ --labels path/to/labels/ --output path/to/output/ --ratio 0.8 --seed 42`
- `python -m segment_toolkit.cli visualize --image path/to/image.jpg --label path/to/label.txt --output path/to/output.jpg`
"""
import typer
from typing import Optional, List
import os
import json
from ..core.mask_to_yolo import MaskToYoloConverter
from ..core.yolo_to_mask import YoloToMaskConverter
from ..core.mask_to_polygon import MaskToPolygonConverter
from ..core.polygon_to_mask import PolygonToMaskConverter
from ..core.dataset_builder import build_yolo_dataset
from ..core.dataset_validator import ISSUES, validate_dataset
from ..core.dataset_preview import preview_dataset
from ..utils.logger import logger

app = typer.Typer(help="Segment Toolkit: Convert segmentation masks to/from YOLO format annotations.")

def _load_classes_from_json(classes_path: Optional[str], keep_ignored: bool = False):
    """
    Reads the --classes file. Stops the command if it is unusable: going on without it would treat a
    colored mask as black and white, and skipping an entry would shift the class IDs after it.
    Colors named null are to be ignored and take no class ID; they are left out unless keep_ignored is set.
    """
    if not classes_path:
        return None
    try:
        with open(classes_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            raise ValueError("it must be a non-empty list")
        classes = []
        for item in data:
            if not (isinstance(item, list) and len(item) == 2 and isinstance(item[0], list) and len(item[0]) == 3):
                raise ValueError(f"invalid entry {item}")
            classes.append((tuple(item[0]), item[1]))
        named = [c for c in classes if c[1] is not None]
        if not named:
            raise ValueError("it names no class")
        return classes if keep_ignored else named
    except (OSError, ValueError) as e:
        logger.error(
            f"Cannot use the classes file {classes_path}: {e}. "
            'Expected JSON like [[[255, 0, 0], "cat"], [[0, 0, 255], "dog"]].'
        )
        raise typer.Exit(code=1)

def _log_error_and_exit(
    command_name: str,
    provided_args: dict,
    missing_args: list,
    mode: str,  # "single", "directory", or "either"
    required_single: dict,
    required_dir: dict
):
    logger.error(f"Error: Missing required arguments for '{command_name}' command.")
    logger.error("\n[Provided Arguments (Real Input Data Taken)]")
    for name, val in provided_args.items():
        logger.error(f"  {name:<35}: {repr(val)}")
        
    if mode == "single":
        logger.error("\n[Required Missing Arguments for Single Conversion]")
        for opt in missing_args:
            desc = required_single.get(opt, "")
            logger.error(f"  {opt:<35}: {desc}")
    elif mode == "directory":
        logger.error("\n[Required Missing Arguments for Folder/Batch Conversion]")
        for opt in missing_args:
            desc = required_dir.get(opt, "")
            logger.error(f"  {opt:<35}: {desc}")
    else:  # "either"
        logger.error("\n[Required Arguments for Single Conversion]")
        for opt, desc in required_single.items():
            logger.error(f"  {opt:<35}: {desc}")
        logger.error("\n[Required Arguments for Folder/Batch Conversion]")
        for opt, desc in required_dir.items():
            logger.error(f"  {opt:<35}: {desc}")
            
    raise typer.Exit(code=1)

def _print_conversion(result, max_listed: int = 10):
    """Prints the summary of the convert command."""
    typer.echo(f"\nConverted   {result.converted} of {result.total} images")
    if result.background:
        typer.echo(f"  {len(result.background)} of them have an empty mask (kept as background images)")
    for title, items in (("Skipped", result.skipped), ("Failed", result.failed)):
        typer.echo(f"{title:<11} {len(items)}")
        for path, reason in items[:max_listed]:
            typer.echo(f"  {os.path.basename(path)}: {reason}")
        if len(items) > max_listed:
            typer.echo(f"  ... and {len(items) - max_listed} more")
    typer.echo("Objects     " + ", ".join(f"{name}: {n}" for name, n in result.objects_per_class.items()))
    typer.echo("Split       " + ", ".join(f"{part}: {n}" for part, n in result.splits.items()))

    notes = []
    missing = [name for name, n in result.objects_per_class.items() if n == 0]
    if missing:
        notes.append(f"no objects of class: {', '.join(missing)}")
    if "val" not in result.splits:
        notes.append("the dataset has no val folder, so data.yaml uses test for validation")
    if result.masks_without_image:
        first = os.path.basename(result.masks_without_image[0])
        notes.append(f"{len(result.masks_without_image)} mask(s) have no image, e.g. {first}")
    if result.holes_filled:
        notes.append(f"holes were filled in {len(result.holes_filled)} image(s): a YOLO polygon is a single outline")
    if result.objects_dropped:
        notes.append(f"{result.objects_dropped} object(s) were too small and left out")
    for note in notes:
        typer.echo(f"Note: {note}")
    typer.echo(f"\nDataset: {os.path.join(result.output_dir, 'data.yaml')}")

@app.command("convert")
def convert(
    output: str = typer.Option(..., "--output", help="New folder for the YOLO dataset."),
    input_dir: Optional[str] = typer.Option(None, "--input", help="Dataset folder with images/ and masks/, or train/, val/ and test/ folders that hold them."),
    images: Optional[str] = typer.Option(None, "--images", help="Image folder, if it is not <input>/images."),
    masks: Optional[str] = typer.Option(None, "--masks", help="Mask folder, if it is not <input>/masks."),
    label_format: str = typer.Option("seg", "--format", help="Label format: seg (polygons), box or obb (rotated boxes)."),
    names: Optional[str] = typer.Option(None, "--names", help="Class names, comma-separated. One name for black-and-white masks."),
    indexed: bool = typer.Option(False, "--indexed", help="Pixel values are class numbers: 1 is the first name, 0 is background, 255 is ignored."),
    classes: Optional[str] = typer.Option(None, "--classes", help="JSON file mapping colors to class names, for colored masks. A color named null is ignored."),
    ground_truth: Optional[str] = typer.Option(None, "--ground-truth", help="CSV/JSON file with one class per image."),
    split: Optional[str] = typer.Option(None, "--split", help="Percentages for train,val or train,val,test (default 70,20,10). An existing split is kept."),
    seed: int = typer.Option(42, "--seed", help="Seed of the random split."),
    epsilon: float = typer.Option(1.0, "--epsilon", "--simplify", help="Polygon simplification in mask pixels (0 keeps every point)."),
    min_area: float = typer.Option(0.0, "--min-area", help="Drop objects of this many mask pixels or fewer (0 keeps all)."),
):
    """
    Turn a folder of images and masks into a training-ready YOLO dataset.
    """
    classes_list = _load_classes_from_json(classes, keep_ignored=True)
    try:
        try:
            percentages = [int(p) for p in split.split(",")] if split is not None else None
        except ValueError:
            raise ValueError(f"--split must be whole numbers like 70,20,10, not {split!r}.") from None
        with typer.progressbar(length=1, label="Converting", show_pos=True) as bar:
            def progress(done: int, total: int):
                bar.length = total
                bar.update(1)

            result = build_yolo_dataset(
                output,
                input_dir=input_dir,
                images_dir=images,
                masks_dir=masks,
                label_format=label_format,
                names=[n.strip() for n in names.split(",") if n.strip()] if names is not None else None,
                classes=classes_list,
                ground_truth=ground_truth,
                indexed=indexed,
                split=percentages,
                seed=seed,
                epsilon=epsilon,
                min_area=min_area,
                progress=progress,
            )
    except (ValueError, OSError) as e:
        logger.error(str(e))
        raise typer.Exit(code=1)
    _print_conversion(result)

def _print_report(report, max_listed: int = 5):
    """Prints the findings of the validate command, grouped by kind."""
    typer.echo(f"\n{'YOLO dataset' if report.kind == 'yolo' else 'Images and masks'}: {report.dataset}")
    typer.echo("Images      " + (", ".join(f"{part}: {n}" for part, n in report.images.items()) or "0"))
    if report.objects_per_class:
        typer.echo("Objects     " + ", ".join(f"{name}: {n}" for name, n in report.objects_per_class.items()))
    for code, (level, title) in ISSUES.items():
        found = [issue for issue in report.issues if issue.code == code]
        if not found:
            continue
        if level == "note":  # Its detail is a count.
            typer.echo(f"\nNOTE: {title}: {found[0].detail}")
            continue
        typer.echo(f"\n{level.upper()}: {title} ({len(found)})")
        for issue in found[:max_listed]:
            typer.echo("  " + ": ".join(text for text in (issue.location, issue.detail) if text))
        if len(found) > max_listed:
            typer.echo(f"  ... and {len(found) - max_listed} more (--json lists all of them)")
    typer.echo(f"\n{len(report.errors)} error(s), {len(report.warnings)} warning(s)")

@app.command("validate")
def validate(
    dataset: str = typer.Argument(..., help="YOLO dataset folder or data.yaml, or a folder of images and masks."),
    strict: bool = typer.Option(False, "--strict", help="Fail on warnings too."),
    json_path: Optional[str] = typer.Option(None, "--json", help="Also write the full report to this JSON file."),
    label_format: str = typer.Option("seg", "--format", help="Mask folders only: the label format you will convert to."),
    names: Optional[str] = typer.Option(None, "--names", help="Mask folders only: class names, as in convert."),
    indexed: bool = typer.Option(False, "--indexed", help="Mask folders only: pixel values are class numbers, as in convert."),
    classes: Optional[str] = typer.Option(None, "--classes", help="Mask folders only: JSON file mapping colors to class names."),
    ground_truth: Optional[str] = typer.Option(None, "--ground-truth", help="Mask folders only: CSV/JSON file with one class per image."),
):
    """
    Check a dataset before training. Exits with code 1 if it has errors.
    """
    classes_list = _load_classes_from_json(classes, keep_ignored=True)
    try:
        with typer.progressbar(length=1, label="Checking", show_pos=True) as bar:
            def progress(done: int, total: int):
                bar.length = total
                bar.update(1)

            report = validate_dataset(
                dataset,
                label_format=label_format,
                names=[n.strip() for n in names.split(",") if n.strip()] if names is not None else None,
                classes=classes_list,
                ground_truth=ground_truth,
                indexed=indexed,
                progress=progress,
            )
        if json_path:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report.to_dict(), f, indent=2)
    except (ValueError, OSError) as e:
        logger.error(str(e))
        raise typer.Exit(code=1)
    _print_report(report)
    if report.errors or (strict and report.warnings):
        raise typer.Exit(code=1)

@app.command("preview")
def preview(
    dataset: str = typer.Argument(..., help="YOLO dataset folder or data.yaml."),
    output: str = typer.Option(..., "--output", help="Picture to write (.png or .jpg)."),
    count: int = typer.Option(12, "--count", help="How many images to show."),
    split: Optional[str] = typer.Option(None, "--split", help="Show only train, val or test."),
    only: Optional[str] = typer.Option(None, "--only", help="Show these images instead of random ones (names, comma-separated)."),
    side_by_side: bool = typer.Option(False, "--side-by-side", help="Show the plain image next to each labeled one."),
    columns: int = typer.Option(4, "--columns", help="Pictures per row."),
    seed: int = typer.Option(42, "--seed", help="Another number picks other images."),
):
    """
    Draw a contact sheet: a sample of a YOLO dataset with its labels, in one picture.
    """
    try:
        shown = preview_dataset(
            dataset,
            output,
            count=count,
            split=split,
            only=[n.strip() for n in only.split(",") if n.strip()] if only else None,
            side_by_side=side_by_side,
            columns=columns,
            seed=seed,
        )
    except (ValueError, OSError) as e:
        logger.error(str(e))
        raise typer.Exit(code=1)
    typer.echo(f"Saved {len(shown)} image(s) to {output}")

@app.command("mask-to-yolo")
def mask_to_yolo(
    image: Optional[str] = typer.Option(None, "--image", "--image-path", help="Path to a single input image."),
    mask: Optional[str] = typer.Option(None, "--mask", "--mask-path", help="Path to a single input binary mask."),
    output_txt: Optional[str] = typer.Option(None, "--output-txt", "--output-txt-path", help="Output file path for single YOLO label txt."),
    image_dir: Optional[str] = typer.Option(None, "--image-dir", help="Directory containing input images."),
    mask_dir: Optional[str] = typer.Option(None, "--mask-dir", help="Directory containing input masks."),
    output_dir: Optional[str] = typer.Option(None, "--output-dir", help="Directory to save generated YOLO label files."),
    class_id: int = typer.Option(0, help="Default Class ID to write."),
    ground_truth: Optional[str] = typer.Option(None, help="Path to GroundTruth.csv/json file."),
    rotated: bool = typer.Option(False, "--rotated", help="Use rotated minimum area bounding box."),
    resize_width: int = typer.Option(640, help="Resize target width."),
    resize_height: int = typer.Option(640, help="Resize target height."),
):
    """
    Convert binary mask(s) to YOLO format bounding box labels.
    """
    converter = MaskToYoloConverter(
        target_size=(resize_width, resize_height),
        bbox_type="rotated" if rotated else "standard",
    )
    
    provided = {
        "--image / --image-path": image,
        "--mask / --mask-path": mask,
        "--output-txt / --output-txt-path": output_txt,
        "--image-dir": image_dir,
        "--mask-dir": mask_dir,
        "--output-dir": output_dir,
    }
    
    req_single = {
        "--image / --image-path": "Path of a single input image.",
        "--mask / --mask-path": "Path of a single input binary mask.",
        "--output-txt / --output-txt-path": "Output file path for single YOLO label txt."
    }
    req_dir = {
        "--image-dir": "Directory containing input images.",
        "--mask-dir": "Directory containing input masks.",
        "--output-dir": "Directory to save generated YOLO label files."
    }

    if image or mask or output_txt:
        if not (image and mask and output_txt):
            missing = []
            if not image:
                missing.append("--image / --image-path")
            if not mask:
                missing.append("--mask / --mask-path")
            if not output_txt:
                missing.append("--output-txt / --output-txt-path")
            _log_error_and_exit("mask-to-yolo", provided, missing, "single", req_single, req_dir)
            
        success = converter.convert_single(image, mask, output_txt, class_id=class_id)
        if not success:
            raise typer.Exit(code=1)
    elif image_dir or mask_dir or output_dir:
        if not (image_dir and mask_dir and output_dir):
            missing = []
            if not image_dir:
                missing.append("--image-dir")
            if not mask_dir:
                missing.append("--mask-dir")
            if not output_dir:
                missing.append("--output-dir")
            _log_error_and_exit("mask-to-yolo", provided, missing, "directory", req_single, req_dir)
            
        converter.convert_dataset(
            image_dir,
            mask_dir,
            output_dir,
            default_class_id=class_id,
            ground_truth=ground_truth,
        )
    else:
        _log_error_and_exit("mask-to-yolo", provided, [], "either", req_single, req_dir)

@app.command("yolo-to-mask")
def yolo_to_mask(
    label: Optional[str] = typer.Option(None, "--label", "--label-path", help="Path to a single input YOLO label txt file."),
    output_mask: Optional[str] = typer.Option(None, "--output-mask", "--output-mask-path", help="Output path for single binary mask png."),
    label_dir: Optional[str] = typer.Option(None, "--label-dir", help="Directory containing YOLO label txt files."),
    output_dir: Optional[str] = typer.Option(None, "--output-dir", help="Directory to save generated binary mask png files."),
    resize_width: int = typer.Option(640, help="Output mask width."),
    resize_height: int = typer.Option(640, help="Output mask height."),
):
    """
    Convert YOLO format bounding box label(s) to binary mask(s).
    """
    converter = YoloToMaskConverter(target_size=(resize_width, resize_height))
    
    provided = {
        "--label / --label-path": label,
        "--output-mask / --output-mask-path": output_mask,
        "--label-dir": label_dir,
        "--output-dir": output_dir,
    }
    
    req_single = {
        "--label / --label-path": "Path to a single input YOLO label txt file.",
        "--output-mask / --output-mask-path": "Output path for single binary mask png."
    }
    req_dir = {
        "--label-dir": "Directory containing YOLO label txt files.",
        "--output-dir": "Directory to save generated binary mask png files."
    }

    if label or output_mask:
        if not (label and output_mask):
            missing = []
            if not label:
                missing.append("--label / --label-path")
            if not output_mask:
                missing.append("--output-mask / --output-mask-path")
            _log_error_and_exit("yolo-to-mask", provided, missing, "single", req_single, req_dir)
            
        success = converter.convert_single(label, output_mask)
        if not success:
            raise typer.Exit(code=1)
    elif label_dir or output_dir:
        if not (label_dir and output_dir):
            missing = []
            if not label_dir:
                missing.append("--label-dir")
            if not output_dir:
                missing.append("--output-dir")
            _log_error_and_exit("yolo-to-mask", provided, missing, "directory", req_single, req_dir)
            
        converter.convert_dataset(label_dir, output_dir)
    else:
        _log_error_and_exit("yolo-to-mask", provided, [], "either", req_single, req_dir)

@app.command("mask-to-polygon")
def mask_to_polygon(
    image: Optional[str] = typer.Option(None, "--image", "--image-path", help="Path to a single input image."),
    mask: Optional[str] = typer.Option(None, "--mask", "--mask-path", help="Path to a single input mask."),
    output_txt: Optional[str] = typer.Option(None, "--output-txt", "--output-txt-path", help="Output file path for single YOLO polygon label."),
    image_dir: Optional[str] = typer.Option(None, "--image-dir", help="Directory containing input images."),
    mask_dir: Optional[str] = typer.Option(None, "--mask-dir", help="Directory containing input masks."),
    output_dir: Optional[str] = typer.Option(None, "--output-dir", help="Directory to save generated polygon label files."),
    class_id: int = typer.Option(0, help="Default Class ID to write."),
    classes: Optional[str] = typer.Option(None, help="Path to JSON file mapping classes to RGB color tuples."),
    ground_truth: Optional[str] = typer.Option(None, help="Path to GroundTruth.csv/json file."),
    epsilon: float = typer.Option(0.0, "--epsilon", "--simplify", help="Polygon simplification epsilon in pixels (0 disables simplification)."),
    min_area: float = typer.Option(0.0, "--min-area", help="Drop objects of this many square pixels or fewer, measured after resizing (0 keeps all)."),
    resize_width: int = typer.Option(640, help="Resize target width."),
    resize_height: int = typer.Option(640, help="Resize target height."),
):
    """
    Convert binary/multi-class mask(s) to YOLO polygon labels.
    """
    classes_list = _load_classes_from_json(classes)
    converter = MaskToPolygonConverter(target_size=(resize_width, resize_height), epsilon=epsilon, min_area=min_area)
    
    provided = {
        "--image / --image-path": image,
        "--mask / --mask-path": mask,
        "--output-txt / --output-txt-path": output_txt,
        "--image-dir": image_dir,
        "--mask-dir": mask_dir,
        "--output-dir": output_dir,
    }
    
    req_single = {
        "--image / --image-path": "Path to a single input image.",
        "--mask / --mask-path": "Path to a single input mask.",
        "--output-txt / --output-txt-path": "Output file path for single YOLO polygon label."
    }
    req_dir = {
        "--image-dir": "Directory containing input images.",
        "--mask-dir": "Directory containing input masks.",
        "--output-dir": "Directory to save generated polygon label files."
    }

    if image or mask or output_txt:
        if not (image and mask and output_txt):
            missing = []
            if not image:
                missing.append("--image / --image-path")
            if not mask:
                missing.append("--mask / --mask-path")
            if not output_txt:
                missing.append("--output-txt / --output-txt-path")
            _log_error_and_exit("mask-to-polygon", provided, missing, "single", req_single, req_dir)
            
        success = converter.convert_single(
            image, mask, output_txt, class_id=class_id, classes=classes_list
        )
        if not success:
            raise typer.Exit(code=1)
    elif image_dir or mask_dir or output_dir:
        if not (image_dir and mask_dir and output_dir):
            missing = []
            if not image_dir:
                missing.append("--image-dir")
            if not mask_dir:
                missing.append("--mask-dir")
            if not output_dir:
                missing.append("--output-dir")
            _log_error_and_exit("mask-to-polygon", provided, missing, "directory", req_single, req_dir)
            
        converter.convert_dataset(
            image_dir,
            mask_dir,
            output_dir,
            default_class_id=class_id,
            classes=classes_list,
            ground_truth=ground_truth,
        )
    else:
        _log_error_and_exit("mask-to-polygon", provided, [], "either", req_single, req_dir)

@app.command("polygon-to-mask")
def polygon_to_mask(
    label: Optional[str] = typer.Option(None, "--label", "--label-path", help="Path to a single input YOLO polygon label txt file."),
    output_mask: Optional[str] = typer.Option(None, "--output-mask", "--output-mask-path", help="Output path for single binary/colored mask png."),
    label_dir: Optional[str] = typer.Option(None, "--label-dir", help="Directory containing YOLO polygon labels."),
    output_dir: Optional[str] = typer.Option(None, "--output-dir", help="Directory to save generated mask png files."),
    classes: Optional[str] = typer.Option(None, help="Path to JSON file mapping classes to RGB color tuples."),
    resize_width: int = typer.Option(640, help="Output mask width."),
    resize_height: int = typer.Option(640, help="Output mask height."),
):
    """
    Convert YOLO polygon label(s) to mask images.
    """
    classes_list = _load_classes_from_json(classes)
    converter = PolygonToMaskConverter(target_size=(resize_width, resize_height))
    
    provided = {
        "--label / --label-path": label,
        "--output-mask / --output-mask-path": output_mask,
        "--label-dir": label_dir,
        "--output-dir": output_dir,
    }
    
    req_single = {
        "--label / --label-path": "Path to a single input YOLO polygon label txt file.",
        "--output-mask / --output-mask-path": "Output path for single binary/colored mask png."
    }
    req_dir = {
        "--label-dir": "Directory containing YOLO polygon labels.",
        "--output-dir": "Directory to save generated mask png files."
    }

    if label or output_mask:
        if not (label and output_mask):
            missing = []
            if not label:
                missing.append("--label / --label-path")
            if not output_mask:
                missing.append("--output-mask / --output-mask-path")
            _log_error_and_exit("polygon-to-mask", provided, missing, "single", req_single, req_dir)
            
        success = converter.convert_single(label, output_mask, classes=classes_list)
        if not success:
            raise typer.Exit(code=1)
    elif label_dir or output_dir:
        if not (label_dir and output_dir):
            missing = []
            if not label_dir:
                missing.append("--label-dir")
            if not output_dir:
                missing.append("--output-dir")
            _log_error_and_exit("polygon-to-mask", provided, missing, "directory", req_single, req_dir)
            
        converter.convert_dataset(label_dir, output_dir, classes=classes_list)
    else:
        _log_error_and_exit("polygon-to-mask", provided, [], "either", req_single, req_dir)

@app.command("split")
def split(
    images: str = typer.Option(..., help="Directory of source images."),
    labels: str = typer.Option(..., help="Directory of source YOLO label txt files."),
    output: str = typer.Option(..., help="Root directory for split dataset outputs."),
    ratio: float = typer.Option(0.8, help="Split ratio for training partition."),
    seed: int = typer.Option(42, help="Seed value for reproduction."),
    names: Optional[str] = typer.Option(
        None, help="Comma-separated class names for data.yaml, in class ID order (e.g. 'cat,dog'). Wins over --ground-truth."
    ),
    ground_truth: Optional[str] = typer.Option(
        None, help="Path to GroundTruth.csv/json file; its class columns become the data.yaml names."
    ),
):
    """
    Randomly split a dataset of images and labels into train/test subfolders and write data.yaml.
    """
    class_names = [n.strip() for n in names.split(",") if n.strip()] if names is not None else None
    converter = MaskToYoloConverter()
    converter.split_dataset(
        images_dir=images,
        labels_dir=labels,
        output_dataset_dir=output,
        split_ratio=ratio,
        seed=seed,
        class_names=class_names,
        ground_truth=ground_truth,
    )

@app.command("visualize")
def visualize(
    image: str = typer.Option(..., help="Path to the source image."),
    label: str = typer.Option(..., help="Path to the YOLO label file."),
    output: str = typer.Option(..., help="Path to save output visualization image."),
    resize_width: int = typer.Option(640, help="Largest preview width; the proportions are kept."),
    resize_height: int = typer.Option(640, help="Largest preview height; the proportions are kept."),
):
    """
    Draw bounding boxes from a YOLO label file onto the source image.
    """
    converter = YoloToMaskConverter(target_size=(resize_width, resize_height))
    success = converter.visualize_label(image, label, output)
    if not success:
        raise typer.Exit(code=1)

@app.command("visualize-mask")
def visualize_mask(
    image: str = typer.Option(..., help="Path to the source image."),
    mask: str = typer.Option(..., help="Path to the binary mask image."),
    output: str = typer.Option(..., help="Path to save output visualization image."),
    resize_width: int = typer.Option(640, help="Largest preview width; the proportions are kept."),
    resize_height: int = typer.Option(640, help="Largest preview height; the proportions are kept."),
):
    """
    Overlay a binary mask onto the source image.
    """
    converter = YoloToMaskConverter(target_size=(resize_width, resize_height))
    success = converter.visualize_mask(image, mask, output)
    if not success:
        raise typer.Exit(code=1)

@app.command("visualize-polygon")
def visualize_polygon(
    image: str = typer.Option(..., help="Path to the source image."),
    label: str = typer.Option(..., help="Path to the YOLO polygon label file."),
    output: str = typer.Option(..., help="Path to save output visualization image."),
    classes: Optional[str] = typer.Option(None, help="Path to JSON file mapping classes to RGB color tuples."),
    resize_width: int = typer.Option(640, help="Largest preview width; the proportions are kept."),
    resize_height: int = typer.Option(640, help="Largest preview height; the proportions are kept."),
):
    """
    Draw polygon segmentation overlay from a YOLO label onto the source image.
    """
    classes_list = _load_classes_from_json(classes)
    converter = PolygonToMaskConverter(target_size=(resize_width, resize_height))
    success = converter.visualize_polygon(image, label, output, classes=classes_list)
    if not success:
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
