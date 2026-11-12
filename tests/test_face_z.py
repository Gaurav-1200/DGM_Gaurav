"""c_omega is zero-initialised: CFMDiTz must equal the pretrained flowavatar model for any z."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.face.cfm_z import CFM_CONFIG, FLOWAVATAR_ROOT, build_z_model  # noqa: E402

CKPT = FLOWAVATAR_ROOT / "checkpoints" / "cfm" / "best.pt"
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="needs the flowavatar CFM checkpoint")


def test_zero_init_matches_base():
    from avatar.cfm import build_cfm_model

    torch.manual_seed(0)
    m = build_z_model(16, CKPT, device="cpu").eval()
    base = build_cfm_model(json.loads(CFM_CONFIG.read_text()), n_speakers=m.v_tokens.shape[0])
    base.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["ema"])
    base.eval()
    x, t = torch.randn(2, 8, 4, 8, 8), torch.rand(2)
    a, p, b, s = torch.randn(2, 8, 768), torch.zeros(2, 8, 3), torch.zeros(2, 8, 1), torch.tensor([0, 5])
    with torch.no_grad():
        assert torch.equal(m(x, t, a, p, b, s, pz=torch.randn(2, 16) * 3), base(x, t, a, p, b, s))
        assert torch.equal(m(x, t, a, p, b, s, pz=None), base(x, t, a, p, b, s))
