"""Memory-conscious execution of the separate pair-conditioned prototype.

No scientific recipe, frozen programme, weights or fit ownership is changed.
Padding covers every node of every supplied donor. Target checkpointing changes
storage and recomputation only; it never detaches the response-to-key path.
"""
import importlib.util
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SOURCE = (Path(__file__).resolve().parent.parent /
          'local_response_field_pair_conditioned_source_preparation_20261203_v1/model.py')
_spec = importlib.util.spec_from_file_location('pair_response_original_source', SOURCE)
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)


def donor_layout(ptr, donor_ids, device):
    bounds = [(ptr[d], ptr[d + 1]) for d in donor_ids.tolist()]
    lengths = torch.tensor([b - a for a, b in bounds], device=device, dtype=torch.long)
    positions = torch.arange(int(lengths.max()), device=device)
    mask = positions[None] < lengths[:, None]
    starts = torch.tensor([a for a, _ in bounds], device=device, dtype=torch.long)
    indices = torch.where(mask, starts[:, None] + positions[None], torch.zeros_like(mask, dtype=torch.long))
    return indices, mask, lengths


class PackedPairConditionedResponseField(original.PairConditionedResponseField):
    def __init__(self, *args, checkpoint_targets=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_targets = checkpoint_targets

    def support_fields(self, h, zc, ptr, donor_ids, observed, positive, support_chunk):
        indices, mask, lengths = donor_layout(ptr, donor_ids, h.device)
        node_keys = self.role_node(h).double()[indices]
        candidate_keys = self.role_candidate(zc).double()
        values = self.value(zc).tanh().double()
        total = node_keys.new_zeros(node_keys.shape)
        for start in range(0, len(zc), support_chunk):
            stop = min(start + support_chunk, len(zc))
            scores = node_keys @ candidate_keys[start:stop].T / math.sqrt(self.width)
            scores = scores.masked_fill(~mask[:, :, None], -float('inf'))
            allocation = scores.softmax(1)
            signed = (2 * positive[:, start:stop] - observed[:, start:stop]).double()
            total = total + allocation @ (signed[:, :, None] * values[None, start:stop])
        e = torch.tanh(total * (lengths / observed.sum(1).clamp_min(1))[:, None, None])
        coarse = e.sum(1) / lengths[:, None]
        return [(e[i, :n] - coarse[i], coarse[i]) for i, n in enumerate(lengths.tolist())]

    def route_query(self, h, zq, ptr, q, donor_ids, fields, candidate_keys):
        indices, mask, lengths = donor_layout(ptr, donor_ids, h.device)
        maximum = mask.shape[1]
        fine = torch.stack([F.pad(f, (0, 0, 0, maximum - len(f))) for f, _ in fields])
        coarse = torch.stack([c for _, c in fields])
        response_fine, response_coarse = self._response_inputs(fine, coarse)
        hq = h[ptr[q]:ptr[q + 1]]
        hd = h[indices]
        p = candidate_keys
        cq = p[:, None, :].expand(-1, len(hq), -1)
        query = hq.double()[None].expand_as(cq)
        qkey = torch.tanh(self.query_match(torch.cat((query, cq, query * cq), -1).to(h.dtype))).double()
        cd = p[:, None, None, :].expand(-1, len(donor_ids), maximum, -1)
        donor = hd.double()[None].expand_as(cd)
        rf = response_fine[None].expand_as(cd)
        rc = response_coarse[None, :, None].expand_as(cd)
        dkey = torch.tanh(self.donor_match(torch.cat((donor, cd, donor * cd, rf, rc), -1).to(h.dtype))).double()
        score = qkey[:, None] @ dkey.transpose(-2, -1) / math.sqrt(self.width)
        score = score.masked_fill(~mask[None, :, None], -float('inf'))
        transport = score.softmax(-1)
        values = transport @ fine[None]
        similarity = F.cosine_similarity(zq[q:q + 1].double(), zq[donor_ids].double(), dim=1)
        compatibility = (score.logsumexp(-1) - lengths.double().log()[None, :, None]).mean(-1) + similarity[None]
        weights = compatibility.softmax(1)
        transferred = (weights[:, :, None, None] * values).sum(1)
        aggregate = weights @ coarse
        if self.arm == 'pair_response_broadcast':
            transferred = transferred.mean(1, keepdim=True).expand_as(transferred)
        return transferred, aggregate

    def residual(self, banks, query_ids, donor_ids, observed, positive, support_chunk, target_chunk):
        h, zq = self.towers[0](banks[0])
        _, zc = self.towers[1](banks[1])
        ptr = banks[0]['ptr'].tolist()
        fields = self.support_fields(h, zc, ptr, donor_ids, observed, positive, support_chunk)
        flat_fields = tuple(t for pair in fields for t in pair)
        keys = torch.tanh(self.candidate_key(zc)).double()
        if self.arm == 'shared_response_aligned':
            keys = keys.mean(0, keepdim=True).expand_as(keys)
        outputs = []
        for q in query_ids.tolist():
            # Bind q now: backward recomputation runs after this loop ends.
            def update(h_arg, zq_arg, key_arg, raw_arg, edge_arg, *field_args, query=q):
                current_fields = list(zip(field_args[::2], field_args[1::2]))
                bank = dict(banks[0], raw=raw_arg, edge=edge_arg)
                return self.update_query(h_arg, zq_arg, ptr, query, bank, donor_ids, current_fields, key_arg)

            chunks = []
            for start in range(0, len(zc), target_chunk):
                stop = min(start + target_chunk, len(zc))
                args = (h, zq, keys[start:stop], banks[0]['raw'], banks[0]['edge'], *flat_fields)
                if self.checkpoint_targets and torch.is_grad_enabled():
                    updated = checkpoint(update, *args, use_reentrant=True, preserve_rng_state=False)
                else:
                    updated = update(*args)
                current = zc[start:stop]
                pair = torch.cat((updated, current, updated * current), -1)
                chunks.append(self.output(torch.tanh(self.pair(pair))).squeeze(-1).double())
            outputs.append(torch.cat(chunks))
        return torch.stack(outputs)
