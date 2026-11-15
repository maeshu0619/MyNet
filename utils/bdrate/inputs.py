"""Resolve explicitly selected evaluation files without guessing a data split."""
from pathlib import Path


def select_dataset_frames(root, frame_indices, sequences=None):
    """Select configured zero-based frame indices independently in each sequence.

    This is an explicit evaluation preset, not automatic train/test splitting.
    Files are ordered by filename; out-of-range indices fail rather than picking
    substitute frames. ``None`` indices means every original PLY in each sequence.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Configured Original GT directory not found: ' + str(root))
    if frame_indices is not None:
        if not frame_indices or any(isinstance(i, bool) or not isinstance(i, int) or i < 0
                                    for i in frame_indices):
            raise ValueError('evaluation_frame_indices must contain nonnegative integer indices, or None')
        if len(set(frame_indices)) != len(frame_indices):
            raise ValueError('Duplicate evaluation_frame_indices')
    if sequences is None:
        directories = sorted(path for path in root.iterdir() if path.is_dir())
    else:
        if not sequences or len(set(sequences)) != len(sequences):
            raise ValueError('evaluation_sequences must contain unique sequence names, or None')
        if any(Path(name).is_absolute() or len(Path(name).parts) != 1
               or name in ('.', '..') for name in sequences):
            raise ValueError('evaluation_sequences must be direct subdirectory names')
        directories = [root / name for name in sequences]
    if not directories:
        raise ValueError('No sequence directory found in: ' + str(root))
    selected = []
    for directory in directories:
        frames = sorted(path for path in directory.glob('*.ply') if path.is_file())
        if not frames:
            raise ValueError('No Original GT PLY found in sequence: ' + str(directory))
        indices = range(len(frames)) if frame_indices is None else frame_indices
        for index in indices:
            if index >= len(frames):
                raise ValueError('Configured frame index {} is out of range for {} ({} files)'.format(
                    index, directory, len(frames)))
            selected.append(str(frames[index].resolve()))
    return selected


def resolve_evaluation_inputs(args):
    """Populate input/normals lists in stable order; no inference or file writes.

    A normals directory must mirror the selected GT directory's relative paths.
    Individual missing normal files remain visible to the existing preflight.
    """
    if args.max_clouds is not None and args.max_clouds < 1:
        raise ValueError('--max-clouds must be positive')
    if args.input_dir:
        if args.input:
            raise ValueError('Choose --input OR --input-dir; clear point_clouds defaults when using a directory')
        root = Path(args.input_dir).expanduser().resolve()
        if not root.is_dir():
            raise ValueError('Evaluation directory not found: ' + str(root))
        pattern = args.input_pattern
        if Path(pattern).is_absolute() or '..' in Path(pattern).parts:
            raise ValueError('--input-pattern must stay within --input-dir')
        candidates = sorted((path for path in root.glob(pattern)
                             if path.is_file() and path.suffix.lower() == '.ply'),
                            key=lambda path: path.relative_to(root).as_posix())
        if args.max_clouds is not None:
            candidates = candidates[:args.max_clouds]
        if not candidates:
            raise ValueError('No evaluation PLY matched: ' + str(root / pattern))
        args.input = [str(path.resolve()) for path in candidates]
        if args.normals_dir:
            if args.normals:
                raise ValueError('Choose --normals OR --normals-dir')
            normals_root = Path(args.normals_dir).expanduser().resolve()
            if not normals_root.is_dir():
                raise ValueError('Normals directory not found: ' + str(normals_root))
            args.normals = [str(normals_root / path.relative_to(root)) for path in candidates]
    else:
        if args.normals_dir:
            raise ValueError('--normals-dir requires --input-dir; use --normals for explicit files')
        if args.input_pattern != '**/*.ply' or args.max_clouds is not None:
            raise ValueError('--input-pattern and --max-clouds require --input-dir')
    resolved = [str(Path(path).expanduser().resolve()) for path in args.input]
    if len(resolved) != len(set(resolved)):
        raise ValueError('Duplicate Original GT path (including symlink aliases)')
    args.input = resolved
