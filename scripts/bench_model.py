"""Time forward+backward of SimVP-FiLM configs on the current GPU (batch 16, bf16)."""
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import SimVPFiLM, count_params
dev = torch.device("cuda")
print(torch.cuda.get_device_name())
cfgs = {"big": dict(hid_S=32, hid_T=256, N_T=6, mlp_ratio=8.0),
        "mid": dict(hid_S=32, hid_T=192, N_T=4, mlp_ratio=4.0),
        "small": dict(hid_S=32, hid_T=128, N_T=4, mlp_ratio=4.0),
        "small16": dict(hid_S=16, hid_T=128, N_T=4, mlp_ratio=4.0)}
for n, c in cfgs.items():
    m = SimVPFiLM(480, film_hidden=64, **c).to(dev)
    opt = torch.optim.AdamW(m.parameters())
    x = torch.rand(16, 10, 2, 120, 160, device=dev); y = torch.rand(16, 5, 2, 120, 160, device=dev)
    cc = torch.randn(16, 480, device=dev)
    for i in range(25):
        if i == 5: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = m(x, cc)
        loss = (torch.exp(l.float()) - y * l.float()).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"{n}: {count_params(m)/1e6:.2f}M params (film {count_params(m.film)/1e6:.3f}M) {(time.time()-t)/20:.3f} s/step")
