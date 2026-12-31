"""Pin the fixed external Codec implementation before reusing physical rows.

No SparsePCGC/Decoder file is modified. An intentional Codec upgrade requires a
new audited source revision and baseline qualification, not a cache bypass flag.
"""
import hashlib
from pathlib import Path
PINNED_SOURCES = {'HowToDebug.py': '64988e5bb98c31ddb5c10e27c496900ba46a3ac273b527f43b1a6bd076676c75',
 'ana_den1.py': 'ea5b45c194ae77811f756c55214724948c2d1e7fcb8381d3e55be06ad30ab795',
 'ana_den2.py': '804bb83f627462584b83f7ce9ddb9ae8879b74391c4ec93f93d3604e83d8e64b',
 'ana_den3.py': 'd268eccf32de42f3e4800d62805787626d9503c5a9e03d5c85c79fd8ee791003',
 'ana_den4.py': '1454a8cbc5805c94721074a19873c38eaa911a307cd38d29c86a7e5064129fb5',
 'ana_den5_v8.py': '5c5937b9e2f1198d23351a8a66aeab5ad39235233f6fd25f5549b722f66fb66f',
 'ana_den6.py': '8ea4daa4566b5393bff42e55c01019383c0abdda28d72ad410f977c84b04cc3e',
 'ana_den6_v2.py': '8ea4daa4566b5393bff42e55c01019383c0abdda28d72ad410f977c84b04cc3e',
 'analyze_occupancy_context_headroom.py': '358bb9105ad2ad336aad5b225f10efe73acaa119ce745ae0e82cb57c67137959',
 'data_utils/__init__.py': 'd4d526d98debd39041c99d3448567287a3866bdc50b0a1538521edac3277cc28',
 'data_utils/data_loader.py': '16d95e820c7477b571dfc6138b57abb58c95b45c57e09c71e18cae9d61686695',
 'data_utils/dataset.py': 'c76e9a951a7fe100d65b31972a127c7e6b4339b7513d772178a48d49e23db018',
 'data_utils/inout.py': '5fad54b23fbf854931f768f21ae0d6e4c3d699afc83fef7952c6620d9494863e',
 'data_utils/partition.py': 'e1ed8c77b6974afdfef9ef560003b0e8c6dd655b6626f123ad79841e89d74e01',
 'data_utils/quantize.py': 'cb5749c66e208b7bc7c90602749e3c2b69d88f1d2fdb4940eb8235c5a314744f',
 'data_utils/sparse_tensor.py': '0f7b48c2f8ae8e674e424f87d4286e09060191f0078aa53667f3a97eca0c6b5d',
 'dt_str.py': '7b92e576cc9cfd3c9e035c66cfcea57275bd7adaf070ff63076ba8babe186c73',
 'enc_flames.py': 'd2eac68289318b8028f359d3cbf7c86d8cda45497dec502b3f42738c390eb406',
 'encoder2decoder.py': '81d9ea7a6959113424623af556c2edf116ee0b06ca31e5e8ad2953bea8c83bb8',
 'encoder_multiple.py': 'e447f69ad1d549bfcc2d2bf7464b8ef63a74e08c6deefa8c1983399cd6a4b296',
 'extension/__init__.py': 'd4d526d98debd39041c99d3448567287a3866bdc50b0a1538521edac3277cc28',
 'extension/bdrate_metrics.py': '9975bb94306cb16d44d3e19ed99d559d211ec2d28f967ac7052fd1a1d72759ff',
 'extension/gpcc.py': 'e6bd597133d9a6230dc1f359729b9e04718bea7d7f0b046d3674930c16d21c60',
 'extension/metrics.py': '8fede2300a21d60d74869240ac60cde73d4f7649b185e15091b972e26cd847e6',
 'extension/tools.py': '5d2ad9c85cd55b793fe3b0f54fabb769f8b6879ccb72a903ddab1a0880da26c7',
 'models/__init__.py': 'd4d526d98debd39041c99d3448567287a3866bdc50b0a1538521edac3277cc28',
 'models/autoencoder.py': '69ceaaaec79e909c5f237075d8cccd4cfff7ed52d4281d2426b184beea813e44',
 'models/decoder.py': 'b8bd9a3c82eb0d660aab7d7cd8132d06ee61b8f9b59fd7d167e7ed73f5f9412d',
 'models/entropy_model.py': '6da560d962725047bf377bb817c5ba4a9c2010ff8ba8e20eb8b2ccf8754db668',
 'models/loss.py': 'a1835317599405e3fb02cc60a1d06d929643605eb88ebc16f29e2a0b4c63a4e3',
 'models/model.py': 'a04af70e966d7975ffc62b1c339828c4ce019aa58c147bcf19c6b18d88f451cd',
 'models/model_offset.py': '3541814b95993f2ad27818d212e30fd5103dc752a0eb8c518319fa3fe30ccaea',
 'models/resnet.py': '33eca6c9a07fbbc29d9a2eb57364b7da446afbdfac117d78c2315fe8239cea33',
 'rd_probe.py': 'c5fda379b1c0b0fffe8875f13bdfd426472c5d0a3c43c085242c31bf9ae3d27e',
 'rd_probe_cd.py': '1dd10de34be9e622ffab682bf58e7bf5618f32f8899b060ca2076c07d313cee6',
 'rd_probe_y.py': '4db6112ca673489401ac62c2b7852b031ae3d857f88d6f9b1fcc0a3732c14f3b',
 'rd_sweep.py': '021718de7f70b41c562059dc9f6c69c874f933b5c61cb4044544d54835fbc204',
 'rd_sweep_cd.py': '93cd9a1c638f53838340a591674b13b2c0421ef9ea40acd5b5ca15df4e659be8',
 'rd_sweep_y.py': '53390907cd3f37a90c525a2b264e599f0f91f548595862f65250d92b9f38ab6d',
 'test/__init__.py': 'd4d526d98debd39041c99d3448567287a3866bdc50b0a1538521edac3277cc28',
 'test/coder.py': '5e40944a304737e74624a840904b195a659ba81bcb24c1551b423b8ebcfa166d',
 'test/test_gpcc_attn.py': 'c3077da30fa7b17c0e19f0faa949ef6f2e98c8ccf03189f134f379d62d476ff8',
 'test/test_gpcc_attn_vcn.py': '2c5923acd0c3ef58b92b92a2190ecf5aeee7f50edc095941bf5ec83e260c16c9',
 'test/test_gpcc_dense.py': '7d64345546c56f6409f41f787987a8c27dd48ecad3eb4e9efaf8a6ef978e1e7d',
 'test/test_gpcc_sparse.py': '09a53823a5ac3a43692f3e7821dd81a542a117d7eee3b2e8246a96036cf4c213',
 'test/test_gpcc_vcn.py': '5512e4c9cdc8535d942069f7dc74910de203f03b5c2f944efbdb49a10c2304f5',
 'test/test_ours_dense.py': 'aa3a679745809ef0bfc415681921517b36ef32b32dc09f16798a61cc3292e83f',
 'test/test_ours_dense_ablation.py': '74776d3d02533d3a9b738eea126e086b09fd773fa7b67be04ef59f31880dfe6e',
 'test/test_ours_sparse.py': 'aeac56062b5ea54611cd0bb704c9cd78dd7eb141b3ff98341533b8243f7d1cf9',
 'test/test_ours_sparse_ablation.py': 'f9bb9245f3b187c4e81e6b9a5e2a423fc66e3d9b7940753e0cb2934c739a6022',
 'train/train.py': '3357ff44fd115f369e24a71c95fbf488bc37408c1b4f466c4175eb866ff6830e',
 'train/train_offset.py': '35e824f48759e6b07a0260243c0e70fbcf66dec8a338001a006651ba7e6e91e8',
 'train/trainer_base.py': '1d25d61cf2d9ed4452e3c15fc9390a4f25a5a1944470b3505cbd4a14f7b35608'}
PINNED_WEIGHTS = {'sp_checkpoint':'b3e1c1bd30f7f54c4671c94f13c126f9c2d5ba0ff240565de490a74329885831',
'sp_ae_checkpoint':'d843e5b24e51e8e4e2eb167a31ea91a3d88e58d042d5c1004fbf7343ce07a5d2',
'sp_sr_checkpoint':'8e60478469f9518223f3e12d0cc1261a30c461f71a8c1153a02fdcb4a6029948'}
def check():
    from utils.bdrate.io import sha256
    from utils.bdrate.route5_actual import default_settings
    root=Path(__file__).resolve().parents[2].parent/'compress/octree/SparsePCGC'
    actual={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*.py')) if '.git' not in p.parts and '__pycache__' not in p.parts}
    if actual!=PINNED_SOURCES:raise ValueError('External SparsePCGC Python source changed; requalify baseline before cache reuse')
    settings=default_settings('cpu')
    for name,digest in PINNED_WEIGHTS.items():
        if sha256(settings[name])!=digest:raise ValueError('Fixed Codec weight changed: '+name)
    return dict(sources=actual,weights=PINNED_WEIGHTS,scope='Pinned Python implementation and weights; original Native numerical contract additionally applies')
