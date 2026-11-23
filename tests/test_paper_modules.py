import tempfile
import unittest
from pathlib import Path

import torch

from evoq3d.config import resolve_config_path
from evoq3d.model.bhqm import BHQM
from evoq3d.model.dec import EvoQ3DDecoder


class PaperModulesTest(unittest.TestCase):
    def test_config_aliases_do_not_redirect_custom_files(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for task in ("res", "gres"):
            old = "BQNet_{}.yaml".format(task)
            target = configs / "EvoQ3D_{}.yaml".format(task)
            self.assertTrue(target.is_file())
            self.assertEqual(resolve_config_path(configs / old), str(target))
            with tempfile.TemporaryDirectory() as tmp:
                custom = Path(tmp) / old
                self.assertEqual(resolve_config_path(custom), str(custom))
                custom.touch()
                self.assertEqual(resolve_config_path(custom), str(custom))

    def test_pmag_and_dfb_pass_both_states_to_the_next_layer(self):
        torch.manual_seed(12)
        decoder = EvoQ3DDecoder(num_layer=2, in_channel=4, d_model=8, nhead=2,
                                hidden_dim=16, iter_pred=True, attn_mask=True,
                                lang_att=True, contrastive_align_loss=True).eval()
        anchors = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]])
        gate, _ = decoder.dfb_geometry_gate(anchors)
        torch.testing.assert_close(gate[0, 0], torch.exp(-decoder.gamma *
                                   torch.tensor([0., 1., 9.]) / (9. + 1e-6)))
        # A checkpoint produced before the rename registers these modules directly.
        state = decoder.state_dict()
        for key in ("scg.0.attn.in_proj_weight", "offset.layers.0.weight",
                    "lia_layers.0.attn.in_proj_weight", "qla_layers.1.attn.in_proj_weight"):
            self.assertIn(key, state)
        scene, text, query = torch.randn(1, 5, 8), torch.randn(1, 4, 8), torch.randn(1, 3, 8)
        scene_padding = torch.tensor([[False, False, False, False, True]])
        text_padding = torch.tensor([[False, False, False, True]])
        for layer in range(2):
            scene, text, query = decoder.forward_pmag(
                layer, scene, text, query, scene_padding, text_padding, None)
            previous = anchors.clone()
            query, anchors = decoder.forward_dfb(layer, query, anchors)
            self.assertFalse(torch.equal(anchors, previous))
        self.assertTrue(query.isfinite().all())
        self.assertTrue(anchors.isfinite().all())

    def test_bhqm_matches_both_anchor_classes_and_gradients(self):
        points = torch.tensor([[[0.], [3.], [1.2], [7.3]]], requires_grad=True)
        matched = torch.tensor([0, 1])
        loss = BHQM(margin=0.3)(points, [(matched, matched)])
        anchors = points[0, :, 0]
        labels = [True, True, False, False]
        losses = []
        for i, anchor in enumerate(anchors):
            positives = [(anchor - q).abs() for j, q in enumerate(anchors) if i != j and labels[i] == labels[j]]
            negatives = [(anchor - q).abs() for j, q in enumerate(anchors) if labels[i] != labels[j]]
            losses.append((max(positives) - min(negatives) + 0.3).relu())
        reference = torch.stack(losses).mean()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, points)[0],
                                   torch.autograd.grad(reference, points)[0])

    def test_bhqm_without_valid_triplets(self):
        for matched in ([], [0], [0, 1]):
            indices = torch.tensor(matched, dtype=torch.long)
            loss = BHQM()(torch.randn(1, 2, 8), [(indices, indices)])
            self.assertEqual(loss.item(), 0.)
            loss.backward()


if __name__ == "__main__":
    unittest.main()
