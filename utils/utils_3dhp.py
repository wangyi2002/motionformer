import os
import numpy as np
from torch.autograd import Variable
import torch

class AccumLoss(object):
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count

def define_error_list(actions):
    error_sum = {}
    error_sum.update({actions[i]: {'p1':AccumLoss(), 'p2':AccumLoss()} for i in range(len(actions))})
    return error_sum


def get_variable(split, target):
    num = len(target)
    var = []
    if split == 'train':
        for i in range(num):
            temp = Variable(target[i], requires_grad=False).contiguous().type(torch.cuda.FloatTensor)
            var.append(temp)
    else:
        for i in range(num):
            temp = Variable(target[i]).contiguous().cuda().type(torch.cuda.FloatTensor)
            var.append(temp)

    return var

def mpjpe_cal(predicted, target):
    assert predicted.shape == target.shape, f"Predicted shape is {predicted.shape} while target is {target.shape}"
    return torch.mean(torch.norm(predicted - target, dim=len(target.shape) - 1))


# Joint groups for PCK/AUC, mapped from MPI official 'relevant' set to H36M 0-indexed order.
# MPI official (1-indexed relevant): Head=[1], Neck=[2], Shou=[3,6], Elbow=[4,7], Wrist=[5,8], Hip=[9,12], Knee=[10,13], Ankle=[11,14]
# H36M order: [pelvis(0), rhip(1), rknee(2), rankle(3), lhip(4), lknee(5), lankle(6), spine(7), neck(8), head_top(9), head(10), lsho(11), lelb(12), lwri(13), rsho(14), relb(15), rwri(16)]
PCK_JOINT_GROUPS = {
    'Head':    [9],              # head_top
    'Neck':    [8],              # neck
    'Shou':    [14, 11],         # right_shoulder, left_shoulder
    'Elbow':   [15, 12],         # right_elbow, left_elbow
    'Wrist':   [16, 13],         # right_wrist, left_wrist
    'Hip':     [1, 4],           # right_hip, left_hip
    'Knee':    [2, 5],           # right_knee, left_knee
    'Ankle':   [3, 6],           # right_ankle, left_ankle
}


def compute_pck_auc(all_errors):
    """
    Compute PCK@150mm and AUC for joint groups following MPI-3DHP official protocol.

    Args:
        all_errors: numpy array (n_frames, 17) — per-joint Euclidean error in mm.

    Returns:
        pck: dict {group_name: pck_value}  (percentage 0-100)
        auc: dict {group_name: auc_value}  (percentage 0-100)
    """
    thresholds = np.arange(0, 155, 5)      # 0:5:150 as in official code
    pck_threshold = 150
    pck_results = {}
    auc_results = {}

    total_joints = 0
    total_pck_curve = np.zeros_like(thresholds, dtype=np.float64)

    for group_name, joint_indices in PCK_JOINT_GROUPS.items():
        group_errors = all_errors[:, joint_indices]  # (n_frames, n_joints)
        n_joints_in_group = len(joint_indices)

        # PCK curve: fraction of joints within threshold for each t
        pck_curve = np.mean(group_errors[..., None] < thresholds[None, None, :], axis=(0, 1))

        auc_results[group_name] = 100.0 * np.mean(pck_curve)
        pck_results[group_name] = 100.0 * np.mean(group_errors < pck_threshold)

        # Weighted contribution to total
        total_pck_curve += pck_curve * n_joints_in_group
        total_joints += n_joints_in_group

    total_pck_curve /= total_joints
    auc_results['Total'] = 100.0 * np.mean(total_pck_curve)
    pck_results['Total'] = 100.0 * np.mean(all_errors < pck_threshold)

    return pck_results, auc_results


def save_checkpoint(checkpoint_path, epoch, lr, optimizer, model, min_p1, wandb_id, last=True):
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)
    file_name = 'last.pth.tr' if last else 'best.pth.tr'
    torch.save({
        'epoch': epoch + 1,
        'lr': lr,
        'optimizer': optimizer.state_dict(),
        'model': model.state_dict(),
        'min_p1': min_p1,
        'wandb_id': wandb_id,
    }, os.path.join(checkpoint_path, file_name))