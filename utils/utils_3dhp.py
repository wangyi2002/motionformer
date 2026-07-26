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


# ==============================================================================
# PCK / AUC 计算 (MPI-INF-3DHP 标准协议)
# ==============================================================================

def pck(predicted, target, threshold=150):
    """
    Percentage of Correct Keypoints.
    Args:
        predicted: (N, J, 3) or (N, 1, J, 3) 预测关节坐标
        target:    (N, J, 3) or (N, 1, J, 3) 真值关节坐标
        threshold: 阈值 (mm), MPI-3DHP 标准为 150
    Returns:
        pck_value: PCK 值 (0~100)
    """
    if predicted.dim() == 4:
        predicted = predicted.squeeze(1)
        target = target.squeeze(1)
    # per-joint Euclidean error: (N, J)
    error = torch.norm(predicted - target, dim=-1)
    correct = (error < threshold).float()
    return correct.mean().item() * 100.0


def pck_per_joint(predicted, target, threshold=150):
    """
    每个关节的 PCK (用于按关节分析).
    Returns: (J,) array of PCK values
    """
    if predicted.dim() == 4:
        predicted = predicted.squeeze(1)
        target = target.squeeze(1)
    error = torch.norm(predicted - target, dim=-1)  # (N, J)
    correct = (error < threshold).float()
    return correct.mean(dim=0).cpu().numpy() * 100.0


def calc_auc(all_errors, max_threshold=150, step=5):
    """
    计算 PCK-AUC (Area Under the Curve).
    Args:
        all_errors: (total_frames, J) 所有测试帧的逐关节误差 (mm)
        max_threshold: 阈值上界, MPI-3DHP 标准为 150 mm
        step: 阈值步长
    Returns:
        auc: AUC 值 (归一化到 0~1)
    """
    thresholds = np.arange(0, max_threshold + step, step)
    pck_values = []
    total_joints = all_errors.size  # total_frames * J
    for t in thresholds:
        pck = np.sum(all_errors < t) / total_joints
        pck_values.append(pck)
    # 梯形积分, 归一化
    auc = np.trapz(pck_values, thresholds) / max_threshold
    return auc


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
