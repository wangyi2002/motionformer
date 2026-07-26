import argparse
import math
import os
import shutil
from datetime import datetime

import numpy as np
import pkg_resources
import torch
import wandb
from torch import optim
from tqdm import tqdm

from loss.pose3d import loss_mpjpe, n_mpjpe, loss_velocity, loss_limb_var, loss_limb_gt, loss_angle, \
    loss_angle_velocity
from loss.pose3d import jpe as calculate_jpe
from loss.pose3d import p_mpjpe as calculate_p_mpjpe
from loss.pose3d import mpjpe as calculate_mpjpe
from loss.pose3d import acc_error as calculate_acc_err
from data.const import H36M_JOINT_TO_LABEL, H36M_UPPER_BODY_JOINTS, H36M_LOWER_BODY_JOINTS, H36M_1_DF, H36M_2_DF, \
    H36M_3_DF
from data.reader.h36m import DataReaderH36M
from data.reader.motion_dataset import MotionDataset3D
from utils.data import flip_data
from utils.tools import set_random_seed, get_config, print_args, create_directory_if_not_exists
from torch.utils.data import DataLoader

from utils.learning import load_model, AverageMeter, decay_lr_exponentially
from utils.tools import count_param_numbers
from utils.data import Augmenter2D


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/h36m/MotionAGFormer-base.yaml", help="Path to the config file.")
    parser.add_argument('-c', '--checkpoint', type=str, metavar='PATH',
                        help='checkpoint directory')
    parser.add_argument('--new-checkpoint', type=str, metavar='PATH', default='checkpoint',
                        help='new checkpoint directory')
    parser.add_argument('--checkpoint-file', type=str, help="checkpoint file name")
    parser.add_argument('-sd', '--seed', default=0, type=int, help='random seed')
    parser.add_argument('--num-cpus', default=12, type=int, help='Number of CPU cores')
    parser.add_argument('--use-wandb', action='store_true')
    parser.add_argument('--wandb-name', default=None, type=str)
    parser.add_argument('--wandb-run-id', default=None, type=str)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    opts = parser.parse_args()
    return opts


def set_optimizer_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_epoch_lr(args, epoch, base_lr):
    scheduler_type = str(getattr(args, 'lr_scheduler', 'exponential')).lower()

    if scheduler_type == 'cosine':
        warmup_epochs = max(0, int(getattr(args, 'warmup_epochs', 0)))
        total_epochs = max(1, int(getattr(args, 'epochs', 1)))
        min_lr_scale = float(getattr(args, 'min_lr_scale', 0.1))
        min_lr_scale = max(0.0, min(1.0, min_lr_scale))
        min_lr = base_lr * min_lr_scale

        # 线性 warmup
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return base_lr * float(epoch + 1) / float(warmup_epochs)

        # 余弦退火
        cosine_total = max(1, total_epochs - warmup_epochs)
        cosine_epoch = max(0, epoch - warmup_epochs)
        progress = min(1.0, float(cosine_epoch) / float(max(1, cosine_total - 1)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (base_lr - min_lr) * cosine

    # 默认：指数衰减
    lr_decay = float(getattr(args, 'lr_decay', 0.99))
    return base_lr * (lr_decay ** epoch)


def train_one_epoch(args, model, train_loader, optimizer, device, losses):
    model.train()
    for x, y in tqdm(train_loader):
        batch_size = x.shape[0]
        x, y = x.to(device), y.to(device)

        with torch.no_grad():
            if args.root_rel:
                y = y - y[..., 0:1, :]
            else:
                y[..., 2] = y[..., 2] - y[:, 0:1, 0:1, 2]  # Place the depth of first frame root to be 0

        pred = model(x)  # (N, T, 17, 3)

        optimizer.zero_grad()

        loss_3d_pos = loss_mpjpe(pred, y)
        loss_3d_scale = n_mpjpe(pred, y)
        loss_3d_velocity = loss_velocity(pred, y)
        loss_lv = loss_limb_var(pred)
        loss_lg = loss_limb_gt(pred, y)
        loss_a = loss_angle(pred, y)
        loss_av = loss_angle_velocity(pred, y)

        loss_total = loss_3d_pos + \
                    args.lambda_scale * loss_3d_scale + \
                    args.lambda_3d_velocity * loss_3d_velocity + \
                    args.lambda_lv * loss_lv + \
                    args.lambda_lg * loss_lg + \
                    args.lambda_a * loss_a + \
                    args.lambda_av * loss_av

        losses['3d_pose'].update(loss_3d_pos.item(), batch_size)
        losses['3d_scale'].update(loss_3d_scale.item(), batch_size)
        losses['3d_velocity'].update(loss_3d_velocity.item(), batch_size)
        losses['lv'].update(loss_lv.item(), batch_size)
        losses['lg'].update(loss_lg.item(), batch_size)
        losses['angle'].update(loss_a.item(), batch_size)
        losses['angle_velocity'].update(loss_av.item(), batch_size)
        losses['total'].update(loss_total.item(), batch_size)

        loss_total.backward()
        
      #梯度裁剪
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
     # 将 total_norm 记录到 losses 字典里
        losses['grad_norm'].update(total_norm.item(), batch_size)
        optimizer.step()

def evaluate(args, model, test_loader, datareader, device):
    print("[INFO] Evaluation")
    results_all = []
    model.eval()
    with torch.no_grad():
        for x, y in tqdm(test_loader):
            x, y = x.to(device), y.to(device)

            if args.flip:
                batch_input_flip = flip_data(x)
                predicted_3d_pos_1 = model(x)
                predicted_3d_pos_flip = model(batch_input_flip)
                predicted_3d_pos_2 = flip_data(predicted_3d_pos_flip)  # Flip back
                predicted_3d_pos = (predicted_3d_pos_1 + predicted_3d_pos_2) / 2
            else:
                predicted_3d_pos = model(x)
            if args.root_rel:
                predicted_3d_pos[:, :, 0, :] = 0  # [N,T,17,3]
            else:
                y[:, 0, 0, 2] = 0

            results_all.append(predicted_3d_pos.cpu().numpy())

    results_all = np.concatenate(results_all)
    results_all = datareader.denormalize(results_all)
    _, split_id_test = datareader.get_split_id()
    actions = np.array(datareader.dt_dataset['test']['action'])
    factors = np.array(datareader.dt_dataset['test']['2.5d_factor'])
    gts = np.array(datareader.dt_dataset['test']['joints_2.5d_image'])
    sources = np.array(datareader.dt_dataset['test']['source'])

    num_test_frames = len(actions)
    frames = np.array(range(num_test_frames))
    action_clips = actions[split_id_test]
    factor_clips = factors[split_id_test]
    source_clips = sources[split_id_test]
    frame_clips = frames[split_id_test]
    gt_clips = gts[split_id_test]
    if args.add_velocity:
        action_clips = action_clips[:, :-1]
        factor_clips = factor_clips[:, :-1]
        frame_clips = frame_clips[:, :-1]
        gt_clips = gt_clips[:, :-1]

    assert len(results_all) == len(action_clips)

    e1_all = np.zeros(num_test_frames)
    jpe_all = np.zeros((num_test_frames, args.num_joints))
    e2_all = np.zeros(num_test_frames)
    acc_err_all = np.zeros(num_test_frames - 2)
    oc = np.zeros(num_test_frames)
    results = {}
    results_procrustes = {}
    results_joints = [{} for _ in range(args.num_joints)]
    results_accelaration = {}
    action_names = sorted(set(datareader.dt_dataset['test']['action']))
    for action in action_names:
        results[action] = []
        results_procrustes[action] = []
        results_accelaration[action] = []
        for joint_idx in range(args.num_joints):
            results_joints[joint_idx][action] = []

    block_list = ['s_09_act_05_subact_02',
                  's_09_act_10_subact_02',
                  's_09_act_13_subact_01']
    for idx in range(len(action_clips)):
        source = source_clips[idx][0][:-6]
        if source in block_list:
            continue
        frame_list = frame_clips[idx]
        action = action_clips[idx][0]
        factor = factor_clips[idx][:, None, None]
        gt = gt_clips[idx]
        pred = results_all[idx]
        pred *= factor

        # Root-relative Errors
        pred = pred - pred[:, 0:1, :]
        gt = gt - gt[:, 0:1, :]
        err1 = calculate_mpjpe(pred, gt)
        jpe = calculate_jpe(pred, gt)
        for joint_idx in range(args.num_joints):
            jpe_all[frame_list, joint_idx] += jpe[:, joint_idx]
        acc_err = calculate_acc_err(pred, gt)
        acc_err_all[frame_list[:-2]] += acc_err
        e1_all[frame_list] += err1
        err2 = calculate_p_mpjpe(pred, gt)
        e2_all[frame_list] += err2
        oc[frame_list] += 1
    for idx in range(num_test_frames):
        if e1_all[idx] > 0:
            err1 = e1_all[idx] / oc[idx]
            err2 = e2_all[idx] / oc[idx]
            action = actions[idx]
            results_procrustes[action].append(err2)
            acc_err = acc_err_all[idx] / oc[idx]
            results[action].append(err1)
            results_accelaration[action].append(acc_err)
            for joint_idx in range(args.num_joints):
                jpe = jpe_all[idx, joint_idx] / oc[idx]
                results_joints[joint_idx][action].append(jpe)
    final_result_procrustes = []
    final_result_joints = [[] for _ in range(args.num_joints)]
    final_result_acceleration = []
    final_result = []

    for action in action_names:
        final_result.append(np.mean(results[action]))
        final_result_procrustes.append(np.mean(results_procrustes[action]))
        final_result_acceleration.append(np.mean(results_accelaration[action]))
        for joint_idx in range(args.num_joints):
            final_result_joints[joint_idx].append(np.mean(results_joints[joint_idx][action]))

    joint_errors = []
    for joint_idx in range(args.num_joints):
        joint_errors.append(
            np.mean(np.array(final_result_joints[joint_idx]))
        )
    joint_errors = np.array(joint_errors)
    e1 = np.mean(np.array(final_result))
    assert round(e1, 4) == round(np.mean(joint_errors), 4), f"MPJPE {e1:.4f} is not equal to mean of joint errors {np.mean(joint_errors):.4f}"
    acceleration_error = np.mean(np.array(final_result_acceleration))
    e2 = np.mean(np.array(final_result_procrustes))
    print('Protocol #1 Error (MPJPE):', e1, 'mm')
    print('Acceleration error:', acceleration_error, 'mm/s^2')
    print('Protocol #2 Error (P-MPJPE):', e2, 'mm')
    print('----------')
    return e1, e2, joint_errors, acceleration_error


def save_checkpoint(checkpoint_path, epoch, lr, optimizer, model, min_mpjpe, wandb_id):
    torch.save({
        'epoch': epoch + 1,
        'lr': lr,
        'optimizer': optimizer.state_dict(),
        'model': model.state_dict(),
        'min_mpjpe': min_mpjpe,
        'wandb_id': wandb_id,
    }, checkpoint_path)


# def maybe_print_model_macs(args, model, device):
#     """
#     打印模型计算量（MACs）与换算后的 FLOPs 信息。
#     约定：1 MAC ≈ 2 FLOPs
#     """
#     try:
#         from torchprofile import profile_macs
#     except Exception as e:
#         print(f"[WARN] Skip MACs profiling: torchprofile unavailable ({e})")
#         return

#     try:
#         model_for_profile = model.module if hasattr(model, 'module') else model
#         was_training = model_for_profile.training
#         model_for_profile.eval()

#         sample = torch.randn(
#             (1, args.n_frames, args.num_joints, args.dim_in),
#             device=device,
#             dtype=torch.float32,
#         )

#         with torch.no_grad():
#             macs = profile_macs(model_for_profile, sample)

#         gmacs = macs / 1e9
#         gflops = (2.0 * macs) / 1e9
#         tflops = gflops / 1e3

#         print(f"[INFO] Model MACs: {macs:,.0f}")
#         print("[INFO] Formula: FLOPs = 2 × MACs")
#         print(f"[INFO] Approx FLOPs: {gflops:.3f} GFLOPs ({tflops:.6f} TFLOPs)")
#         print(f"[INFO] Approx MACs: {gmacs:.3f} GMACs")

#         if was_training:
#             model_for_profile.train()
#     except Exception as e:
#         print(f"[WARN] Failed to profile MACs: {e}")

def maybe_print_model_macs(args, model, device):
    """
    打印模型计算量（MACs）与换算后的 FLOPs 信息。
    约定：1 MAC ≈ 2 FLOPs

    采用多引擎回退策略，兼容 Mamba2 等自定义 Triton/CUDA 算子：
      1. torchprofile  →  2. fvcore  →  3. calflops  →  4. 跳过
    """
    model_for_profile = model.module if hasattr(model, 'module') else model
    was_training = model_for_profile.training
    model_for_profile.eval()

    sample = torch.randn(
        (1, args.n_frames, args.num_joints, args.dim_in),
        device=device,
        dtype=torch.float32,
    ).contiguous()  # 确保 stride 对齐，避免 causal_conv1d 报错

    macs = None

    # ── 方法 1: torchprofile ──
    try:
        from torchprofile import profile_macs
        with torch.no_grad():
            macs = profile_macs(model_for_profile, sample)
    except Exception as e:
        print(f"[WARN] torchprofile failed ({type(e).__name__}), trying fvcore...")

    # ── 方法 2: fvcore ──
    if macs is None:
        try:
            from fvcore.nn import FlopCountAnalysis
            with torch.no_grad():
                flops = FlopCountAnalysis(model_for_profile, sample).total()
            macs = int(flops / 2.0)
        except Exception as e:
            print(f"[WARN] fvcore failed ({type(e).__name__}), trying calflops...")

    # ── 方法 3: calflops ──
    if macs is None:
        try:
            from calflops import calculate_flops
            flops, _, = calculate_flops(
                model_for_profile,
                input_shape=(1, args.n_frames, args.num_joints, args.dim_in),
                output_as_string=False,
                print_detailed=False,
            )
            macs = int(flops / 2.0)
        except Exception as e:
            print(f"[WARN] calflops failed ({type(e).__name__})")

    # ── 输出结果 ──
    if macs is not None:
        gmacs = macs / 1e9
        gflops = (2.0 * macs) / 1e9
        tflops = gflops / 1e3

        print(f"[INFO] Model MACs: {macs:,.0f}")
        print("[INFO] Formula: FLOPs = 2 × MACs")
        print(f"[INFO] Approx FLOPs: {gflops:.3f} GFLOPs ({tflops:.6f} TFLOPs)")
        print(f"[INFO] Approx MACs: {gmacs:.3f} GMACs")
    else:
        n_params = sum(p.numel() for p in model_for_profile.parameters() if p.requires_grad)
        print(f"[WARN] All profiling engines failed (custom Triton/CUDA ops not traceable).")
        print(f"[INFO] Trainable parameters: {n_params:,}")
        print(f"[INFO] Suggestion: switch DataParallel → DDP, or run `pip install fvcore calflops`")

    if was_training:
        model_for_profile.train()




def backup_best_checkpoint(checkpoint_path_best, epoch, mpjpe):
    """为当前最佳模型额外备份一份，避免后续覆盖或误操作丢失。"""
    if not os.path.exists(checkpoint_path_best):
        return None
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    backup_name = f"best_epoch_{epoch + 1:03d}_mpjpe_{mpjpe:.4f}_{stamp}.pth.tr"
    backup_path = os.path.join(os.path.dirname(checkpoint_path_best), backup_name)
    shutil.copy2(checkpoint_path_best, backup_path)
    return backup_path


def train(args, opts):
    print_args(args)
    create_directory_if_not_exists(opts.new_checkpoint)

    train_dataset = MotionDataset3D(args, args.subset_list, 'train')
    test_dataset = MotionDataset3D(args, args.subset_list, 'test')

    common_loader_params = {
        'batch_size': args.batch_size,
        'num_workers': opts.num_cpus - 1,
        'pin_memory': True,
        'prefetch_factor': (opts.num_cpus - 1) // 3,
        'persistent_workers': True
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common_loader_params)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_loader_params)

    datareader = DataReaderH36M(n_frames=args.n_frames, sample_stride=1,
                                data_stride_train=args.n_frames // 3, data_stride_test=args.n_frames,
                                dt_root='data/motion3d', dt_file=args.dt_file)  # Used for H36m evaluation

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args)
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model)
    model.to(device)

    n_params = count_param_numbers(model)
    print(f"[INFO] Number of parameters: {n_params:,}")
    maybe_print_model_macs(args, model, device)

    lr = args.learning_rate
    # optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
    #                         lr=lr,
    #                         weight_decay=args.weight_decay)
 
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # 1. 拦截 Mamba 官方底层的免死金牌 (如 A_log, D 等)
        if hasattr(param, "_no_weight_decay") and param._no_weight_decay:
            no_decay_params.append(param)
            
        elif len(param.shape) == 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        elif "gate" in name or "adj" in name or  'pos_embed' in name:
            no_decay_params.append(param)
            
        else:
            decay_params.append(param)

    # 组装优化器参数字典
    optimizer_grouped_parameters = [
        {'params': decay_params, 'weight_decay': args.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}  # 核心豁免区
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)
   

    epoch_start = 0
    min_mpjpe = float('inf')  # Used for storing the best model
    wandb_id = opts.wandb_run_id if opts.wandb_run_id is not None else wandb.util.generate_id()

    if opts.checkpoint:
        checkpoint_path = os.path.join(opts.checkpoint, opts.checkpoint_file if opts.checkpoint_file else "latest_epoch.pth.tr")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage,weights_only=False)
            model.load_state_dict(checkpoint['model'], strict=True)

            if opts.resume:
                lr = checkpoint['lr']
                epoch_start = checkpoint['epoch']
                optimizer.load_state_dict(checkpoint['optimizer'])
                min_mpjpe = checkpoint['min_mpjpe']
                if 'wandb_id' in checkpoint and opts.wandb_run_id is None:
                    wandb_id = checkpoint['wandb_id']
        else:
            print("[WARN] Checkpoint path is empty. Starting from the beginning")
            opts.resume = False

    if not opts.eval_only:
        if opts.resume:
            if opts.use_wandb:
                wandb.init(id=wandb_id,
                        project='MotionMetaFormer',
                        resume="allow",
                        settings=wandb.Settings(start_method='fork'))
        else:
            print(f"Run ID: {wandb_id}")
            if opts.use_wandb:
                wandb.init(id=wandb_id,
                        name=opts.wandb_name,
                        project='MotionMetaFormer',
                        settings=wandb.Settings(start_method='fork'))
                wandb.config.update({"run_id": wandb_id})
                wandb.config.update(args)
                installed_packages = {d.project_name: d.version for d in pkg_resources.working_set}
                wandb.config.update({'installed_packages': installed_packages})

    checkpoint_path_latest = os.path.join(opts.new_checkpoint, 'latest_epoch.pth.tr')
    checkpoint_path_best = os.path.join(opts.new_checkpoint, 'best_epoch.pth.tr')

    for epoch in range(epoch_start, args.epochs):
        if opts.eval_only:
            evaluate(args, model, test_loader, datareader, device)
            exit()

        lr = get_epoch_lr(args, epoch, args.learning_rate)
        set_optimizer_lr(optimizer, lr)

        print(f"[INFO] epoch {epoch}")
        loss_names = ['3d_pose', '3d_scale', '2d_proj', 'lg', 'lv', '3d_velocity', 'angle', 'angle_velocity', 'total','grad_norm']
        losses = {name: AverageMeter() for name in loss_names}

        train_one_epoch(args, model, train_loader, optimizer, device, losses)

        mpjpe, p_mpjpe, joints_error, acceleration_error = evaluate(args, model, test_loader, datareader, device)

        if mpjpe < min_mpjpe:
            min_mpjpe = mpjpe
            save_checkpoint(checkpoint_path_best, epoch, lr, optimizer, model, min_mpjpe, wandb_id)
        save_checkpoint(checkpoint_path_latest, epoch, lr, optimizer, model, min_mpjpe, wandb_id)

        joint_label_errors = {}
        for joint_idx in range(args.num_joints):
            joint_label_errors[f"eval_joints/{H36M_JOINT_TO_LABEL[joint_idx]}"] = joints_error[joint_idx]
        
        # 提取网络内部的门控和图拓扑状态用于 Wandb 监控
        # ==========================================================
        gate_values = []
        gate_spatial_values = []
        gate_temporal_values = []
        gate_t_x_values = []
        gate_t_z_values = []
        adj_entropies = []
        
        for name, module in model.named_modules():
            if module.__class__.__name__ == 'DynamicGCN':
                masked_adj = module.adj + module.inf_mask
                prob = torch.nn.functional.softmax(masked_adj, dim=-1)
                entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=-1).mean()
                adj_entropies.append(entropy.item())
                
        for name, param in model.named_parameters():
            if 'gate_t_x' in name:
                active_gate = torch.sigmoid(param).mean().item()
                gate_values.append(active_gate)
                gate_temporal_values.append(active_gate)
                gate_t_x_values.append(active_gate)
            elif 'gate_t_z' in name:
                active_gate = torch.sigmoid(param).mean().item()
                gate_values.append(active_gate)
                gate_temporal_values.append(active_gate)
                gate_t_z_values.append(active_gate)
            elif 'gate_x' in name or 'gate_z' in name:
                active_gate = torch.sigmoid(param).mean().item()
                gate_values.append(active_gate)
                gate_spatial_values.append(active_gate)

        avg_gate_mean = sum(gate_values) / len(gate_values) if gate_values else 0.0
        avg_gate_spatial_mean = sum(gate_spatial_values) / len(gate_spatial_values) if gate_spatial_values else 0.0
        avg_gate_temporal_mean = sum(gate_temporal_values) / len(gate_temporal_values) if gate_temporal_values else 0.0
        avg_gate_t_x = sum(gate_t_x_values) / len(gate_t_x_values) if gate_t_x_values else 0.0
        avg_gate_t_z = sum(gate_t_z_values) / len(gate_t_z_values) if gate_t_z_values else 0.0
        avg_adj_entropy = sum(adj_entropies) / len(adj_entropies) if adj_entropies else 0.0
        
        if opts.use_wandb:
            wandb.log({
                'lr': lr,
                'train/loss_3d_pose': losses['3d_pose'].avg,
                'train/loss_3d_scale': losses['3d_scale'].avg,
                'train/loss_3d_velocity': losses['3d_velocity'].avg,
                'train/loss_2d_proj': losses['2d_proj'].avg,
                'train/loss_lg': losses['lg'].avg,
                'train/loss_lv': losses['lv'].avg,
                'train/loss_angle': losses['angle'].avg,
                'train/angle_velocity': losses['angle_velocity'].avg,
                'train/total': losses['total'].avg,
               #new
                'monitor/grad_norm': losses['grad_norm'].avg,
                'monitor/gate_mean': avg_gate_mean,
                'monitor/gate_spatial_mean': avg_gate_spatial_mean,
                'monitor/gate_temporal_mean': avg_gate_temporal_mean,
                'monitor/gate_t_x_mean': avg_gate_t_x,
                'monitor/gate_t_z_mean': avg_gate_t_z,
                'monitor/adj_entropy': avg_adj_entropy,
                
                'eval/mpjpe': mpjpe,
                'eval/acceleration_error': acceleration_error,
                'eval/min_mpjpe': min_mpjpe,
                'eval/p-mpjpe': p_mpjpe,
                'eval_additional/upper_body_error': np.mean(joints_error[H36M_UPPER_BODY_JOINTS]),
                'eval_additional/lower_body_error': np.mean(joints_error[H36M_LOWER_BODY_JOINTS]),
                'eval_additional/1_DF_error': np.mean(joints_error[H36M_1_DF]),
                'eval_additional/2_DF_error': np.mean(joints_error[H36M_2_DF]),
                'eval_additional/3_DF_error': np.mean(joints_error[H36M_3_DF]),
                **joint_label_errors
            }, step=epoch + 1)

    # 学习率由 get_epoch_lr 在每个 epoch 开头统一更新

    if opts.use_wandb:
        artifact = wandb.Artifact(f'model', type='model')
        artifact.add_file(checkpoint_path_latest)
        artifact.add_file(checkpoint_path_best)
        wandb.log_artifact(artifact)


def main():
    opts = parse_args()
    set_random_seed(opts.seed)
    torch.backends.cudnn.benchmark = False
    args = get_config(opts.config)
    
    train(args, opts)


if __name__ == '__main__':
    main()
