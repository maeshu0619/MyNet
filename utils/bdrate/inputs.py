"""Resolve explicitly selected evaluation files without guessing a data split."""
from pathlib import Path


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
