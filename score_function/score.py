import torch
import random
import numpy as np
from torch import nn

THR1, THR2 = 1e-4, 1e-3

def score_nds(network, device, inputs, targets, args):
    network = network.to(device)
    inputs = inputs.to(device)
    targets = targets.to(device)

    SCORES = get_score(network, inputs, targets, nn.CrossEntropyLoss().cuda(), args)
    return SCORES

def get_score(net, inputs, targets, loss_fn, args):
    split_data = 2
    result_meco = []
    batch_size = len(inputs)//split_data
    net.K = np.zeros((batch_size, batch_size))
    iteration = 0

    Params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    expressivity_scores = []
    def forward_az_scores(module, data_input, data_output):
        if iteration == 0:
            feat = data_output.detach().clone()
            b, c, h, w = feat.size()
            feat = feat.permute(0, 2, 3, 1).contiguous().view(b * h * w, c)
            m = feat.mean(dim=0, keepdim=True)
            feat = feat - m
            sigma = torch.mm(feat.transpose(1, 0), feat) / (feat.size(0))
            s = torch.linalg.eigvalsh(sigma)  # faster version for computing eignevalues, can be adopted since sigma is symmetric
            prob_s = s / s.sum()
            score = (-prob_s) * torch.log(prob_s + 1e-8)
            score = score.sum().item()
            expressivity_scores.append(score)
        else:
            pass


    def forward_nwot(module, inp, out):
        if iteration == 0:
            inp = inp[0].view(inp[0].size(0), -1)
            # x = (inp > 0).float()  # binary indicator
            x = torch.gt(inp, 0).float()
            K = x @ x.t()
            K2 = (1. - x) @ (1. - x.t())
            net.K = net.K + K.cpu().numpy() + K2.cpu().numpy()
        else:
            pass

    def forward_meco(module, data_input, data_output):
        if iteration == 0:
            fea = data_output[0].detach()
            n = fea.shape[0]
            if n > 3:
                fea = fea.reshape(n, -1)
                idxs = random.sample(range(n), 4)
                fea = fea[idxs, :]
                corr = torch.corrcoef(fea)
                corr.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                values = torch.linalg.eigvalsh(corr)  # eigvalsh is more efficient for symmetric matrices
                result = torch.min(values) * n / 4
                result_meco.append(result.cpu().item())
        else:
            pass

    for name, module in net.named_modules():
        module.register_forward_hook(forward_meco)
        if 'Conv2d' in str(type(module)):
            module.register_forward_hook(forward_az_scores)
        if 'ReLU' in str(type(module)):
            module.register_forward_hook(forward_nwot)

    net.zero_grad()
    grad_dict = {}
    net.train()
    N = inputs.shape[0]
    SNIP = 0
    NTK = 0
    Sweetimator = 0

    for sp in range(split_data):
        st = sp * N // split_data
        en = (sp + 1) * N // split_data

        if args.ptype == 'nasbench101':
            logits, _  = net(inputs[st:en])
        elif args.ptype == 'nasbench201' or args.ptype == 'nasbenchsss':
            _, logits = net(inputs[st:en])
        elif args.ptype == 'DARTS': # DARTS search space
            logits = net(inputs[st:en])
        else:   #nds
            logits, _ = net(inputs[st:en])

        loss = loss_fn(logits, targets[st:en])
        loss.backward()
        grad_dict, snip, ntk, sweetimator = getgrad(net, grad_dict, sp)
        SNIP = SNIP + snip
        NTK = NTK + ntk
        Sweetimator = Sweetimator + sweetimator
        iteration = iteration + 1
    SZiCo = caculate_zico(grad_dict)

    expressivity_scores = np.array(expressivity_scores)
    AZP = np.min(expressivity_scores[1:] - expressivity_scores[:-1])
    AZE = np.sum(expressivity_scores)


    result_meco = np.array(result_meco)
    result_meco[np.isnan(result_meco) | np.isinf(result_meco)] = 1e-8
    MeCo = np.sum(result_meco)
    SNIP = SNIP.item()
    NTK = NTK.item()
    Sweetimator = Sweetimator.item()
    _, NASWOT = np.linalg.slogdet(net.K)
    if np.isnan(NASWOT) or np.isinf(NASWOT):
        NASWOT = 1e-8
    if np.isnan(SZiCo) or np.isinf(SZiCo):
        SZiCo = 1e-8

    AZE = float(AZE) if not np.isnan(AZE) else 1e-8     # there are many nan values in AZE
    AZP = np.exp(AZP) if not np.isnan(AZP) else 1e-8    # AZP is <0, need to make it >0


    MeCo = max(1e-8, MeCo)
    SZiCo = max(1e-8, SZiCo)
    SNIP = max(1e-8, SNIP)
    NTK = max(1e-8, NTK)
    Sweetimator = max(1e-8, Sweetimator)

    return NASWOT, MeCo, Params, SNIP, NTK, SZiCo, Sweetimator, AZE, AZP

def getgrad(model: torch.nn.Module, grad_dict: dict, step_iter=0):
    snip, ntk, sweetimator = 0,0,0

    if step_iter == 0:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Conv2d) or isinstance(mod, nn.Linear):
                try:
                    mgrad = mod.weight.grad
                    if mgrad is not None:
                        grad_dict[name] = [mgrad.data.cpu().reshape(-1).numpy()]
                        v = (mgrad.data).abs()
                        snip += (v * mod.weight.data).abs().sum()
                        ntk += (mgrad ** 2).sum()
                        sweetimator += ((v >= THR1) * (v < THR2)).sum()
                    else:
                        grad_dict[name] = [torch.zeros_like(mod.weight).cpu().numpy()]

                except Exception as e:
                    print('zico getgrad')
                    print(e)
                    continue
    else:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Conv2d) or isinstance(mod, nn.Linear):
                try:
                    grad_dict[name].append(mod.weight.grad.data.cpu().reshape(-1).numpy() if mod.weight.grad is not None else torch.zeros_like(mod.weight).cpu().numpy())  # add

                except Exception as e:
                    print('zico getgrad')
                    print(e)
                    continue

    return grad_dict, snip, ntk, sweetimator


def caculate_zico(grad_dict):
    for i, modname in enumerate(grad_dict.keys()):
        grad_dict[modname] = np.array(grad_dict[modname])

    szico = 0

    for j, modname in enumerate(grad_dict.keys()):
        nsr_std = np.std(grad_dict[modname], axis=0)
        nonzero_idx = np.nonzero(nsr_std)[0]
        nsr_mean_abs = np.mean(np.abs(grad_dict[modname]), axis=0)

        v = np.abs(grad_dict[modname])[0][nonzero_idx]
        tmp = nsr_mean_abs[nonzero_idx] / nsr_std[nonzero_idx]

        tmpsum_sweet = np.sum((v >= THR1) * (v < THR2) * tmp)

        if not tmpsum_sweet == 0:
            szico += np.log(tmpsum_sweet)

    return szico
