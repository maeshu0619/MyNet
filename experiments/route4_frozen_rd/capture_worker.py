"""Read-only observer around the unchanged legacy inference entry point."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from models.modules.voxel_edit_controller import VoxelEditController
    from utils.bdrate.io import save_json
    import utils.bdrate.inference_worker as existing
    request = json.loads(Path(sys.argv[1]).read_text())
    folder = Path(request['folder'])
    original = VoxelEditController.build_joint_voxel_edit_plan
    count = [0]

    def observe(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if result is not None:
            _, debug = result
            plan = debug.get('single_plan_shadow_teacher')
            if plan is None:
                raise RuntimeError('Inference did not expose the executed atomic plan')
            save_json(folder / ('captured_plan_%02d.json' % count[0]), dict(
                candidates=plan['candidates'], operation_order=plan['operation_order'],
                selected_counts=debug['selected_counts'],
                selection='unchanged Network selected order; read-only return observer'))
            count[0] += 1
        return result

    VoxelEditController.build_joint_voxel_edit_plan = observe
    try:
        existing.main()
    finally:
        VoxelEditController.build_joint_voxel_edit_plan = original
    if count[0] != 1:
        raise RuntimeError('Expected one Plan, observed %d' % count[0])


if __name__ == '__main__':
    main()
