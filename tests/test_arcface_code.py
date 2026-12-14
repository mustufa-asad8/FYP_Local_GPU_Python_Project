"""Architecture-only tests; synthetic tensors are not a recognition validation."""
import pytest
import numpy as np

torch = pytest.importorskip('torch')


"""Validate ArcFace margin logits and normalized recognition-backbone outputs."""

def test_arcface_margin_loss_shapes_and_gradients():
    """Check ArcFace output dimensions and gradient propagation through the margin."""
    from train_arcface import model_parts
    _, margin = model_parts(pretrained=False, dim=16, classes=3, scale=16, margin=.35)
    vectors = torch.nn.functional.normalize(torch.randn(4,16,requires_grad=True),dim=1)
    labels=torch.tensor([0,1,2,0],dtype=torch.long)
    logits=margin(vectors,labels)
    assert logits.shape==(4,3)
    assert torch.isfinite(logits).all()
    loss=torch.nn.functional.cross_entropy(logits,labels)
    loss.backward()
    assert margin.weight.grad is not None
    assert torch.isfinite(margin.weight.grad).all()


def test_recognition_backbone_unit_features():
    """Ensure the embedding network emits finite unit-length feature vectors."""
    from train_arcface import model_parts
    model,_=model_parts(pretrained=False,dim=32,classes=2)
    model.eval()
    with torch.inference_mode():
        out=model(torch.rand(2,3,112,112))
    assert out.shape==(2,32)
    assert np.allclose(torch.linalg.vector_norm(out,dim=1).numpy(), [1.,1.],atol=1e-4)
