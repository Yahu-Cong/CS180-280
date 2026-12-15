import sys, torch, numpy as np
from PIL import Image
from moge.model.v2 import MoGeModel
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
m = MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal").to(dev).eval()
for p, out in zip(sys.argv[1::2], sys.argv[2::2]):
    img = np.array(Image.open(p).convert('RGB'))
    t = torch.tensor(img/255, dtype=torch.float32, device=dev).permute(2,0,1)
    with torch.no_grad(): r = m.infer(t, use_fp16=False)
    np.savez(out, points=r['points'].cpu().numpy(), mask=r['mask'].cpu().numpy(), normal=r['normal'].cpu().numpy() if 'normal' in r else 0, rgb=img)
    print(out, r['points'].shape)
