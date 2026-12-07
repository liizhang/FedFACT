"""Calibration coefficients for fairness comparisons with observed support."""

import torch


def _reciprocal_on_support(probabilities):
    inverse = torch.zeros_like(probabilities)
    observed = probabilities > 0
    inverse[observed] = 1 / probabilities[observed]
    return inverse


class Calibration:
    """Keep global and local constraints independent when a group is absent."""

    def __init__(self, data_info, cid, groups, labels, fairness_type, metric,
                 validate_local=False):
        self.groups = groups
        self.labels = labels
        self.fairness_type = fairness_type
        self.metric = metric

        def counts(table):
            return torch.tensor([[float(table[a][y]) for y in labels] for a in groups],
                                dtype=torch.float64)

        global_counts = counts(data_info['train_A_Y_info'])
        local_counts = counts(data_info['train_client_A_Y_info'][cid])
        local_support = local_counts > 0
        local_groups = local_counts.sum(dim=1) > 0
        if validate_local:
            validation_counts = counts(data_info['val_client_A_Y_info'][cid])
            local_support &= validation_counts > 0
            local_groups &= validation_counts.sum(dim=1) > 0

        total = float(data_info['train_num'])
        self.client_weight = float(local_counts.sum()) / total
        self.global_joint = global_counts / total
        self.local_joint = local_counts / total
        self.global_group = self.global_joint.sum(dim=1)
        self.local_group = self.local_joint.sum(dim=1)
        self.global_group_inverse = _reciprocal_on_support(self.global_group)
        self.local_group_inverse = _reciprocal_on_support(self.local_group)
        self.global_joint_inverse = _reciprocal_on_support(self.global_joint)
        self.local_joint_inverse = _reciprocal_on_support(self.local_joint)
        self.global_label_inverse = _reciprocal_on_support(self.global_joint.sum(dim=0))
        self.local_label_inverse = _reciprocal_on_support(self.local_joint.sum(dim=0))

        global_support = global_counts > 0
        global_groups = self.global_group > 0
        if fairness_type == 'binary' and metric == 'DP':
            self.global_mask = (global_groups.sum() == 2).expand(2)
            self.local_mask = (local_groups.sum() == 2).expand(2)
        elif fairness_type == 'binary' and metric == 'EO':
            # Rows of the binary EO duals are ordered Y=1, then Y=0.
            self.global_mask = (global_support.sum(dim=0) == 2).flip(0)
            self.local_mask = (local_support.sum(dim=0) == 2).flip(0)
        elif metric == 'DP':
            self.global_mask = (global_groups & (global_groups.sum() >= 2))[:, None]
            self.local_mask = (local_groups & (local_groups.sum() >= 2))[:, None]
        elif metric == 'EOP':
            self.global_mask = global_support & (global_support.sum(dim=0) >= 2)
            self.local_mask = local_support & (local_support.sum(dim=0) >= 2)
        else:
            raise ValueError(f'Unsupported {fairness_type} fairness metric: {metric}')

    def matrices(self, lamb, mu, shift_nonnegative=False):
        """Return M(a, k) while zeroing coefficients of undefined comparisons."""
        if self.fairness_type == 'binary':
            changes = self._binary_changes(lamb, mu)
        else:
            changes = self._multiclass_changes(lamb, mu)
        identity = torch.eye(len(self.labels), dtype=changes.dtype, device=changes.device)
        matrices = identity - changes
        if shift_nonnegative:
            # Match the cost-sensitive training convention for negative entries.
            minimum = matrices.min().item()
            if minimum < 0:
                matrices = matrices - minimum + 0.001
        return {a: matrices[index] for index, a in enumerate(self.groups)}

    def _binary_changes(self, lamb, mu):
        sign = lamb.new_tensor([2 * a - 1 for a in self.groups])
        changes = lamb.new_zeros((len(self.groups), len(self.labels), len(self.labels)))
        if self.metric == 'DP':
            global_delta = (lamb[0] - lamb[1]) * self.global_mask[0].to(lamb)
            local_delta = (mu[0] - mu[1]) * self.local_mask[0].to(mu)
            adjustment = (global_delta * self.global_group_inverse.to(lamb)
                          + local_delta * self.local_group_inverse.to(mu))
            changes[:, :, 1] = (sign * adjustment)[:, None]
        else:
            global_delta = (lamb[:, 0] - lamb[:, 1]) * self.global_mask.to(lamb)
            local_delta = (mu[:, 0] - mu[:, 1]) * self.local_mask.to(mu)
            adjustment = (global_delta.flip(0) * self.global_joint_inverse.to(lamb)
                          + local_delta.flip(0) * self.local_joint_inverse.to(mu))
            changes[:, :, 1] = sign[:, None] * adjustment
        return changes

    def _multiclass_changes(self, lamb, mu):
        global_delta = (lamb[0] - lamb[1]) * self.global_mask.to(lamb[0])
        local_delta = (mu[0] - mu[1]) * self.local_mask.to(mu[0])
        if self.metric == 'DP':
            global_adjustment = (global_delta * self.global_group_inverse[:, None].to(lamb[0])
                                 - global_delta.sum(dim=0))
            # Preserve the existing local DP coefficient P(K=k | A=a).
            client_given_group = self.local_group * self.global_group_inverse
            local_adjustment = (local_delta - client_given_group[:, None].to(mu[0]) *
                                local_delta.sum(dim=0)) * self.local_group_inverse[:, None].to(mu[0])
            adjustment = global_adjustment + local_adjustment
            return adjustment[:, None, :].expand(-1, len(self.labels), -1)

        global_adjustment = (global_delta * self.global_joint_inverse.to(lamb[0])
                             - global_delta.sum(dim=0) * self.global_label_inverse.to(lamb[0]))
        local_adjustment = (local_delta * self.local_joint_inverse.to(mu[0])
                            - local_delta.sum(dim=0) * self.local_label_inverse.to(mu[0]))
        local_adjustment = local_adjustment * (self.local_joint > 0).to(mu[0])
        return torch.diag_embed(global_adjustment + local_adjustment)

    def penalties(self, lamb, mu):
        """Keep masked parameters connected to autograd with zero gradients."""
        if self.fairness_type == 'binary' and self.metric == 'EO':
            global_pair = lamb.sum(dim=1)
            local_pair = mu.sum(dim=1)
        else:
            global_pair = lamb[0] + lamb[1]
            local_pair = mu[0] + mu[1]
        global_penalty = (global_pair * self.global_mask.to(global_pair)).abs().sum()
        local_penalty = (local_pair * self.local_mask.to(local_pair)).abs().sum()
        return global_penalty, local_penalty
