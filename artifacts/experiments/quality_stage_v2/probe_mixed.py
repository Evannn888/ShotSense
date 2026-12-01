"""CPU development probe using unchanged pinned author network/utilities."""
import sys
from pathlib import Path
import json, hashlib, time
ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT/'data/external_models/mixedillwb'
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(BUNDLE/'research_dependencies'))
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from src import ops, wb_net
from DeepWB.arch.deep_wb_single_task import deepWBnet
from DeepWB.utilities.deepWB import deep_wb

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
OUT = ROOT/'data/user_photo_diagnostics/quality-stage-v2'
OUT.mkdir(exist_ok=True)

def main():
    nets=[]
    for name in ('t','s'):
        net=deepWBnet()
        net.load_state_dict(torch.load(BUNDLE/f'DeepWB/models/net_{name}.pth',map_location='cpu',weights_only=True))
        nets.append(net.eval())
    net=wb_net.WBnet(device='cpu',inchnls=9)
    net.load_state_dict(torch.load(BUNDLE/'models/WB_model_p_128_D_S_T.pth',map_location='cpu',weights_only=True))
    net.eval()
    records=[]
    for path in sorted((ROOT/'data/user_photo_diagnostics/practical-stage-v1/evaluation').glob('*/decoded.png')):
        start=time.perf_counter()
        a=np.asarray(Image.open(path).convert('RGB'),dtype=np.float64)/255
        with torch.inference_mode():
            t,s=deep_wb(a,task='editing',net_t=nets[0],net_s=nets[1],device='cpu')
            small=[ops.imresize.imresize(x,output_shape=(256,256)) for x in (a,s,t)]
            mapped=[a]+[np.clip(ops.apply_mapping_func(a,ops.get_mapping_func(small[0],x)),0,1) for x in small[1:]]
            tensor=torch.cat([ops.to_tensor(x,dims=3) for x in small],dim=0)[None].float()
            _,weights=net(tensor)
            weights=F.interpolate(weights,size=a.shape[:2],mode='bilinear',align_corners=True)[0].numpy()
            output=sum(weights[i,...,None]*x for i,x in enumerate(mapped))
        dest=OUT/path.parent.name;dest.mkdir(exist_ok=True)
        Image.fromarray(np.uint8(np.clip(output*255+.5,0,255))).save(dest/'mixed.png')
        records.append(dict(id=path.parent.name,seconds=time.perf_counter()-start,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),weight_means=weights.mean(axis=(1,2)).tolist()))
        print(records[-1],flush=True)
    (ROOT/'artifacts/experiments/quality_stage_v2/mixed_results.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
