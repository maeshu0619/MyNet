import json
import shutil
from pathlib import Path

from experiments.route9_joint.common import SOURCE, read_json
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256

PREVIOUS = SOURCE.parent / "route9_precision_20261210"
MANIFEST = PREVIOUS / "selected.json"
SHA = "82205ea832d1b15d3d019035b4798797fa2aa8c27482fda6bf94c9ec0ead23eb"
TRAIN = (
    (0, 1.25),
    (1, 1.25),
    (2, 1.5),
    (3, 1.5),
    (4, 1.75),
    (6, 1.75),
    (8, 1.5),
    (10, 1.25),
)
FOLLOW = ((5, 1.25), (7, 1.5), (9, 1.75), (11, 1.5), (2, 1.25), (10, 1.75))
TRAIN_LIMIT = 100
FOLLOW_LIMIT = 65
FORMAL_LIMIT = 140
SHORT = 45


def protect(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(MANIFEST)
    checkpoint = Path(manifest["checkpoint"])
    if manifest["name"] != "11_fine_plus" or sha256(checkpoint) != SHA:
        raise ValueError("保護済みcheckpointのhashが一致しません")
    path = output / "protected"
    path.mkdir(exist_ok=True)
    files = {"checkpoint.pth": checkpoint, "selected.json": MANIFEST}
    for group in ("fixed", "development"):
        files[f"{group}.json"] = (
            PREVIOUS / "evaluation" / f"{group}_fine_plus" / "summary.json"
        )
    hashes = {str(p): sha256(p) for p in files.values()}
    for name, source in files.items():
        target = path / name
        if not target.exists():
            shutil.copyfile(source, target)
            target.chmod(0o444)
        if sha256(target) != hashes[str(source)]:
            raise ValueError("保存済み保護コピーの内容が一致しません")
    for group in ("fixed", "development"):
        item = read_json(path / f"{group}.json")["models"]["11_fine_plus"]
        if item["score"] != manifest[group] or any(
            x["valid"] != 4 for x in item["curves"]
        ):
            raise ValueError("比較基準のスコアが一致しません")
    settings = dict(
        source_hashes=hashes,
        protocol_sha256=sha256(SOURCE / "protocol.json"),
        train=TRAIN,
        follow=FOLLOW,
        train_actual_limit=TRAIN_LIMIT,
        follow_actual_limit=FOLLOW_LIMIT,
        validation_actual_limit=FORMAL_LIMIT,
        short=SHORT,
        min_width=1.25,
        max_width=1.75,
        hypotheses=[
            "top regret anchored to 11_fine_plus",
            "measured coverage-guided placement with equal X0",
            "active follow-up using provisional learned ranker",
        ],
        test_used=False,
    )
    f = output / "plan.json"
    if f.exists():
        if read_json(f) != json.loads(json.dumps(settings)):
            raise ValueError("保存済みの方針と一致しません")
    else:
        atomic_json(f, settings)
    return path
