"""初期互換・勾配・単位・共通Loader・side変換を小規模検証する。"""
import tempfile,unittest,struct,ast,subprocess
from pathlib import Path
import numpy as np
import torch
from models.route8.policy import CountPolicy
from models.route8.entry import requested
from experiments.route8.adapter import physical_record,PointCloudDataset
from utils.bdrate.io import write_geometry,read_vertices,sha256

class Tests(unittest.TestCase):
    def test_joint_loss_prefers_improvement_in_both_metrics(self):
        from experiments.route8.train import loss_for
        scores=torch.zeros(3,2,requires_grad=True)
        row=dict(cost=torch.tensor([[0.,0.],[-2.,-2.],[-1.,-10.]]),support=torch.ones(3,2,dtype=torch.bool))
        loss_for(scores,row,'joint_kl').backward()
        self.assertLess(float(scores.grad[1,0]),float(scores.grad[2,0]))
        self.assertTrue(torch.equal(scores.grad[:,1],torch.zeros(3)))

    def test_legal_parent_growth_after_legacy_rejection(self):
        from experiments.route5_spatial.sr_diagnosis import correct_counts
        from experiments.route8.realize import repair_increase
        full=np.array([(x,y,z) for x in range(2,8) for y in range(1,7) for z in range(8)],dtype=np.int64)
        points=full[(full[:,0]==2)|(full[:,0]==7)|(full[:,1]==1)|(full[:,1]==6)|(full[:,2]==0)|(full[:,2]==7)]
        self.assertEqual(len(np.unique(points//2,axis=0)),44)
        self.assertIsNone(correct_counts(points,210,46,0,fit_count_budget=True))
        repaired=repair_increase(points,210,46)
        self.assertIsNotNone(repaired);edited,ops=repaired
        self.assertEqual(len(edited),210);self.assertEqual(len(np.unique(edited//2,axis=0)),46)
        self.assertTrue(np.array_equal(np.unique(edited//4,axis=0),np.unique(points//4,axis=0)))
        self.assertTrue(np.array_equal(edited.min(0),points.min(0)));self.assertTrue(np.array_equal(edited.max(0),points.max(0)))
        self.assertTrue(ops['legal_repair_used'])

    def test_interrupted_request_preserves_finished_cache(self):
        import json
        from experiments.route8.recovery import pending_folder
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'codec';folder.mkdir();(folder/'request.json').write_text('{}');(folder/'partial.bin').write_bytes(b'partial')
            pending_folder(folder);self.assertFalse(folder.exists())
            archived=list(Path(tmp).glob('codec.interrupted_*'));self.assertEqual(len(archived),1)
            self.assertEqual((archived[0]/'partial.bin').read_bytes(),b'partial')
            folder.mkdir();(folder/'result.json').write_text(json.dumps(dict(bits=100)))
            before=(folder/'result.json').stat().st_mtime_ns;pending_folder(folder)
            self.assertEqual((folder/'result.json').stat().st_mtime_ns,before)

    def test_quality_labels_never_enter_features(self):
        from models.route8.features import context_extra,encode_extra
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'classifier.npz';np.savez(path,logits=np.linspace(-3,3,100).astype(np.float32))
            inp=dict(logits=str(path),baseline=dict(voxel_size=2.,bits=10000,d1_psnr=50.,d2_psnr=53.),
                prune=dict(bits=9800,d1_psnr=49.,d2_psnr=52.),n0=100,n1=20,n2=5)
            entry=dict(nearest_median=1.,points=110,density=.2)
            before=context_extra(inp,entry)
            inp['baseline']['d1_psnr']=-123.;inp['prune']['d2_psnr']=float('inf')
            after=context_extra(inp,entry)
            self.assertTrue(all(np.array_equal(a,b) for a,b in zip(before,after)))

    def test_raw_nonmonotone_is_not_strict_success(self):
        from experiments.route8.rd import curves,matched
        from experiments.route6_diagnosis.run import curves as old_curves
        q=np.arange(9,dtype=float)+40;bits=np.arange(9,dtype=float)*100+1000
        rows=[dict(bits=b,bpp=b/1000,d1_psnr=x,d2_psnr=x+2) for b,x in zip(bits,q)]
        self.assertEqual(curves(rows,rows),old_curves(rows,rows))
        rows[4]['bits']=rows[3]['bits']-8;rows[4]['bpp']=rows[4]['bits']/1000
        r=curves(rows,rows)['d1']['akima']
        self.assertEqual(r['strict_status'],'invalid');self.assertEqual(r['anchor_points'],9)
        self.assertAlmostEqual(r['bd_rate_percent'],0)
        self.assertIsNone(matched(rows,dict(bits=1000,d1_psnr=39),'d1')['rate_percent'])
    def test_real_coordinates_quantized_once(self):
        from experiments.route8.adapter import Reference
        from utils.bdrate.grid_route import quantize_original
        with tempfile.TemporaryDirectory() as tmp:
            reference=Reference(dict(origin=[-.3,0.,0.]),Path(tmp))
            x=np.array([[-.3,.1,.2],[.12,.42,.92],[.119,.421,.921]])
            grid=reference.grid(x,.25)
            self.assertTrue(np.array_equal(grid,[[0,0,1],[2,2,4]]))
            scaled=Reference(dict(origin=[-30.,0.,0.]),Path(tmp))
            self.assertTrue(np.array_equal(grid,scaled.grid(x*100,25)))
            integer=np.array([[2,4,6],[0,0,0],[2,4,6],[1,3,5]])
            ref=Reference(dict(origin=[0.,0.,0.]),Path(tmp))
            self.assertTrue(np.array_equal(ref.grid(integer,1.25),quantize_original(integer,1.25)))

    def test_old_train_ast_unchanged(self):
        root=Path(__file__).resolve().parents[2]
        before=ast.parse(subprocess.check_output(['git','show','HEAD:train.py'],cwd=root,text=True))
        after=ast.parse((root/'train.py').read_text())
        found=False
        for node in after.body:
            if isinstance(node,ast.If) and node.body and isinstance(node.body[0],ast.ImportFrom) and node.body[0].module=='models.route8.entry':
                node.body=node.body[3:];found=True;break
        self.assertTrue(found);self.assertEqual(ast.dump(before),ast.dump(after))

    def test_loss_support_is_not_inference_mask(self):
        from experiments.route8.train import loss_for
        scores=torch.tensor([[0.,0.],[1.,1.],[3.,3.]],requires_grad=True)
        row=dict(cost=torch.tensor([[0.,0.],[-1.,-2.],[float('nan'),float('nan')]]),support=torch.tensor([[True,True],[True,True],[False,False]]))
        loss=loss_for(scores,row,'kl');loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad[2].sum()),0)
        self.assertEqual(int(scores.min(1).values.argmax()),2)

    def test_candidate_permutation(self):
        torch.manual_seed(7);m=CountPolicy();torch.nn.init.normal_(m.dual.weight,std=.01)
        x=torch.randn(68);a=torch.randn(10,11);e=torch.randn(10,12);order=torch.tensor([0,5,2,8,1,9,7,3,4,6])
        self.assertTrue(torch.allclose(m.metric_scores(x,a,e)[:,order],m.metric_scores(x,a[order],e[order]),atol=1e-6))

    def test_legacy_dispatch(self):
        for x in ('1','2','3','4','5','6','7','True','False'):self.assertFalse(requested(['--test_route',x]))
        self.assertTrue(requested(['--test_route','8']))
        self.assertFalse(requested(['--test_route','8','--test_route','7']))

    def test_dual_gradient_and_checkpoint(self):
        torch.manual_seed(1);m=CountPolicy();x=torch.randn(68);a=torch.randn(8,11);extra=torch.randn(8,12)
        before={k:v.clone() for k,v in m.state_dict().items()};o=torch.optim.Adam(m.parameters(),lr=.001)
        target=torch.randn(1,8,2);loss=torch.nn.functional.smooth_l1_loss(m.predicted_cost(x,a,extra),target)
        loss.backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertGreater(float(m.dual.weight.grad.norm()),0);self.assertGreater(float(m.condition.weight.grad.norm()),0)
        o.step();self.assertFalse(torch.equal(before['dual.weight'],m.dual.weight))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'model.pth';torch.save(dict(config=m.config(),model=m.state_dict(),optimizer=o.state_dict()),p)
            d=torch.load(p);n=CountPolicy(**d['config']);n.load_state_dict(d['model']);p2=torch.optim.Adam(n.parameters());p2.load_state_dict(d['optimizer'])
            self.assertTrue(torch.equal(m(x,a,extra),n(x,a,extra)))

    def test_physical_side_and_loader(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);xyz=np.array([[1.,2,3],[2,2,3],[1,3,3]])
            write_geometry(p/'source.ply',xyz);record=dict(source=str(p/'source.ply'),source_sha256=sha256(p/'source.ply'))
            self.assertTrue(np.array_equal(PointCloudDataset([record])[0]['coordinates'],xyz))
            write_geometry(p/'decoded.ply',xyz*1.25);(p/'main.bin').write_bytes(b'abc')
            fmt='<8sBId3dIQ';raw=struct.pack(fmt,b'MYSP0001',0,2,1.25,0.,0.,0.,2,0)+np.array([3,2],dtype='<u8').tobytes();(p/'side.bin').write_bytes(raw)
            actual=dict(streams=[str(p/'main.bin'),str(p/'side.bin')],decoded_path=str(p/'decoded.ply'),bits=8*(3+len(raw)))
            result=physical_record(actual,dict(origin=[10.,-3.,1.]),p/'physical')
            self.assertEqual(result['bits'],actual['bits']);h=struct.unpack(fmt,Path(result['streams'][1]).read_bytes()[:struct.calcsize(fmt)])
            self.assertTrue(np.array_equal(np.array(h[4:7])*h[3],np.array([10.,-3.,1.])))
            self.assertTrue(np.array_equal(read_vertices(result['decoded_path'])[0],(xyz+np.array(h[4:7]))*h[3]))
            self.assertTrue(np.allclose(read_vertices(result['decoded_path'])[0],xyz*1.25+[10.,-3.,1.],rtol=0,atol=2e-15))
            decimal=physical_record(actual,dict(origin=[10.1,-3.7,1.2]),p/'decimal')
            h2=struct.unpack(fmt,Path(decimal['streams'][1]).read_bytes()[:struct.calcsize(fmt)])
            self.assertTrue(np.array_equal(read_vertices(decimal['decoded_path'])[0],(xyz+np.array(h2[4:7]))*h2[3]))

if __name__=='__main__':unittest.main()
