"""Check the 2400 export and the adapter's 50 Hz frame construction on CPU."""
from runtime import Policy, ROOT
import json
import torch

p = Policy()
assert p.contract['model_sha256'] == 'afc3f15004e1236d2b142209e2ee84e979f8debc9e64e7964c4a2287fa2a1be0'
calibration = json.loads((ROOT/'config/calibration.template.json').read_text())
assert [entry['urdf'] for entry in calibration['joint_mapping']] == p.contract['joint_names']
q = torch.linspace(-.12,.12,12)
dq = q.flip(0)
omega = torch.tensor([.1,-.02,.03])
gravity = torch.tensor([0.,0.,-1.])
past = torch.zeros(1,270)
last = torch.zeros(12)
for vx, yaw, expected_wz in [(0.,.4,0.),(.02,.42,0.),(.2,.48,-.08),(.2,.1,.2),(0.,.1,0.)]:
    frame = torch.cat((torch.tensor([2*vx,0.,expected_wz]),omega*.25,gravity,q,dq*.05,last))
    past = torch.cat((frame.view(1,45),past[:,:225]),dim=1)
    action,target,kp,kd = p.model(past)
    actual = p.target(vx,q,dq,omega,gravity,yaw)
    assert torch.allclose(p.history,past,atol=1e-6)
    assert torch.allclose(actual,target[0],atol=1e-6)
    assert torch.equal(target, action*.25)
    assert (kp==80).all() and (kd==2).all()
    last = action[0].detach()
print('PASS model2400 CPU inference, frame order, previous action, heading hold and target scaling')
