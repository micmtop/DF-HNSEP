"""Channel-tag dependency tracing + structured pruning + weight transplant.

Every tensor channel is tagged `(module_path, teacher_output_channel_index)`.
Concatenation concatenates tags; spatial/slicing ops preserve channel tags.
For each conv in the pruned model we know (a) which teacher output channels we
keep (`out_idx`, chosen by activation RMS importance) and (b) which teacher
input channels arrive at each input slot (`in_idx`, resolved by looking up the
student input tags in the teacher's input tag list at that module).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn
import torch.fx as fx
from torch.fx import GraphModule, Tracer
from torch.fx.passes.shape_prop import ShapeProp

from backend.vocoder.hnsep_nets import Conv2DBNActiv, LSTMModule, Mean, Encoder, Decoder, ASPPModule
from .model import PrunedBaseNet, MaskExport


class _Tracer(Tracer):
    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        # Recurse into these custom containers so conv leaves are visible.
        if isinstance(m, (PrunedBaseNet, Encoder, ASPPModule, Mean)):
            return False
        # Treat Conv2DBNActiv, Decoder (single conv1) and LSTMModule as atomic ops.
        if isinstance(m, (Conv2DBNActiv, Decoder, LSTMModule)):
            return True
        return super().is_leaf_module(m, module_qualified_name)


class Tags:
    __slots__ = ("items",)

    def __init__(self, items):
        self.items = tuple(items)

    def __repr__(self):
        return f"Tags({len(self.items)})"


def _propagate_tags(gm: GraphModule, input_nchan: int, out_idx_map: Dict[str, List[int]]):
    """Returns (node_tags: dict[node -> Tags|None], in_idx_map for conv modules).

    For conv-like module nodes, node_tags holds its OUTPUT channel tags; for
    computing weight in_idx we also need its INPUT tags -> stored in in_tags_map.
    """
    node_tags: Dict[fx.Node, Tags | None] = {}
    in_tags_map: Dict[str, Tuple[Tags | None, ...]] = {}

    def get_arg_tags(a):
        if isinstance(a, Tags):
            return a
        if isinstance(a, fx.Node):
            v = node_tags.get(a)
            return v if isinstance(v, Tags) else None
        if isinstance(a, (tuple, list)):
            for x in a:
                r = get_arg_tags(x)
                if r is not None:
                    return r
        return None

    for node in gm.graph.nodes:
        op = node.op
        res = None
        if op == "placeholder":
            res = Tags(("input", i) for i in range(input_nchan))
        elif op == "call_module":
            mod = gm.get_submodule(node.target)
            in_t = get_arg_tags(node.args)
            if isinstance(mod, (Conv2DBNActiv, nn.Conv2d)):
                key = str(node.target)
                in_tags_map[key] = in_t.items if in_t else None
                keep = out_idx_map[key]
                res = Tags((key, int(j)) for j in keep)
            elif isinstance(mod, Decoder):
                key = str(node.target)
                tx = node_tags[node.args[0]]
                ts = node_tags[node.args[1]] if len(node.args) > 1 else None
                if ts is not None:
                    merged_in = tx.items + ts.items
                else:
                    merged_in = tx.items
                in_tags_map[key] = merged_in
                keep = out_idx_map[key]
                res = Tags((key, int(j)) for j in keep)
            elif isinstance(mod, LSTMModule):
                key = str(node.target)
                in_tags_map[key] = in_t.items if in_t else None
                res = Tags(((key, "lstm"), 0) for _ in range(1))
            else:
                res = in_t
        elif op == "call_function":
            fn = node.target
            if fn is torch.cat:
                cat_in = node.args[0]
                dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)
                if dim != 1:
                    # concatenation along frequency axis: channel count/meaning unchanged
                    first = get_arg_tags(cat_in[0])
                    res = first
                else:
                    merged = []
                    for t in cat_in:
                        tt = get_arg_tags(t)
                        if tt is None:
                            raise RuntimeError(f"cat input without tags at {node}: {t}")
                        merged.extend(tt.items)
                    res = Tags(merged)
            elif fn is __import__("operator").getitem:
                val_tags = get_arg_tags(node.args[0])
                idx = node.args[1]
                if val_tags is not None:
                    if isinstance(idx, tuple):
                        if len(idx) > 1 and isinstance(idx[1], slice):
                            res = Tags(val_tags.items[idx[1]])
                        else:
                            res = Tags(val_tags.items)
                    else:
                        res = Tags(val_tags.items)
            else:
                res = get_arg_tags(node.args) or get_arg_tags(node.kwargs.values())
        elif op == "call_method":
            mname = str(node.target)
            if mname == "size":
                res = None
            else:
                # mean(dim=-2), repeat(1,1,h,1), permute, etc. preserve channels
                if mname == "repeat":
                    rep = node.args[1] if len(node.args) > 1 else node.kwargs.get("repeats")
                    if isinstance(rep, (tuple, list)) and rep[0] != 1:
                        raise RuntimeError(f"channel repeat != 1 at {node}")
                res = get_arg_tags(node.args) or get_arg_tags(node.kwargs.values())
        node_tags[node] = res
    return node_tags, in_tags_map


def _strip_net_prefix(path: str) -> str:
    return path[4:] if path.startswith("net.") else path


@dataclass
class PrunePlan:
    out_idx: Dict[str, List[int]]          # model-relative module path -> kept teacher out channels
    lstm_hid: Dict[str, Tuple[List[int], List[int]]]  # model-rel path -> (fwd_idx, bwd_idx)


def build_prune_plan(teacher_net, student_net, importance: Dict[str, torch.Tensor],
                     n_lstm_hidden_scores: Dict[str, torch.Tensor] | None = None) -> PrunePlan:
    """Compute channel indices to keep for every prunable module."""
    teacher_wrap = MaskExport(teacher_net).eval()
    student_wrap = MaskExport(student_net).eval()

    tr_s, tr_t = _Tracer(), _Tracer()
    gm_s = GraphModule(student_wrap, tr_s.trace(student_wrap))
    gm_t = GraphModule(teacher_wrap, tr_t.trace(teacher_wrap))
    gm_s.recompile()
    gm_t.recompile()

    # Run tag propagation on teacher to know every conv's teacher input tag list.
    # For teacher, all outputs kept in natural order: derive out counts from model modules.
    def module_out_count(gm, target):
        mod = gm.get_submodule(target)
        if isinstance(mod, Conv2DBNActiv):
            return mod.conv[0].out_channels
        if isinstance(mod, Decoder):
            return mod.conv1.conv[0].out_channels
        if isinstance(mod, nn.Conv2d):
            return mod.out_channels
        if isinstance(mod, LSTMModule):
            return 1
        raise TypeError(type(mod))

    t_out_idx = {}
    for node in gm_t.graph.nodes:
        if node.op == "call_module":
            mod = gm_t.get_submodule(node.target)
            if isinstance(mod, (Conv2DBNActiv, nn.Conv2d, Decoder, LSTMModule)):
                t_out_idx[str(node.target)] = list(range(module_out_count(gm_t, node.target)))
    # patch teacher LSTM tag handling: _propagate_tags uses ((key, "lstm"), 0) for LSTM output
    _, _ = _propagate_tags(gm_t, 2, t_out_idx)
    t_node_tags, t_in_tags = _propagate_tags(gm_t, 2, t_out_idx)

    # First pass for student: we need student out_idx before computing in_idx of downstream convs.
    # Compute student out_idx purely from student graph conv out_channels and teacher importance.
    s_out_idx: Dict[str, List[int]] = {}
    for node in gm_s.graph.nodes:
        if node.op == "call_module":
            mod = gm_s.get_submodule(node.target)
            key = str(node.target)
            if isinstance(mod, nn.Conv2d):
                # final mask conv: always keep all output channels (2)
                s_out_idx[key] = list(range(mod.out_channels))
            elif isinstance(mod, (Conv2DBNActiv, Decoder)):
                need = mod.conv1.conv[0].out_channels if isinstance(mod, Decoder) else mod.conv[0].out_channels
                rel_key = _strip_net_prefix(key) + (".conv1" if isinstance(mod, Decoder) else "")
                imp = importance[rel_key]
                if imp.numel() < need:
                    raise ValueError(f"importance size {imp.numel()} < needed {need} for {key}")
                if need == imp.numel():
                    idx = list(range(need))
                else:
                    idx = sorted(torch.argsort(imp, descending=True)[:need].tolist())
                s_out_idx[key] = idx

    # Validate every needed channel count is <= teacher count
    for key, idx in s_out_idx.items():
        t_need = max(idx) + 1 if idx else 0
        # full teacher out count from importance tensor or teacher module
        t_full = importance.get(key if key in importance else _strip_net_prefix(key))
        if t_full is not None and (len(idx) > t_full.numel()):
            raise ValueError(f"kept {len(idx)} > teacher {t_full.numel()} at {key}")

    s_node_tags, s_in_tags = _propagate_tags(gm_s, 2, s_out_idx)

    # Compute exact in_idx for every conv module by tag lookup in teacher's input tags.
    in_idx_map: Dict[str, List[int]] = {}
    out_idx_map_rel: Dict[str, List[int]] = {}
    for node in gm_s.graph.nodes:
        if node.op != "call_module":
            continue
        mod = gm_s.get_submodule(node.target)
        key = str(node.target)
        rel = _strip_net_prefix(key)
        if isinstance(mod, nn.Conv2d):
            t_in = t_in_tags[key]
            s_in = s_in_tags[key]
            in_idx_map[rel] = [t_in.index(tag) for tag in s_in]
            out_idx_map_rel[rel] = s_out_idx[key]
        elif isinstance(mod, Conv2DBNActiv):
            t_in = t_in_tags[key]
            s_in = s_in_tags[key]
            in_idx_map[rel] = [t_in.index(tag) for tag in s_in]
            out_idx_map_rel[rel] = s_out_idx[key]
        elif isinstance(mod, Decoder):
            t_in = t_in_tags[key]
            s_in = s_in_tags[key]
            ckey = rel + ".conv1"
            in_idx_map[ckey] = [t_in.index(tag) for tag in s_in]
            out_idx_map_rel[ckey] = s_out_idx[key]
        elif isinstance(mod, LSTMModule):
            t_in = t_in_tags[key]
            s_in = s_in_tags[key]
            in_idx_map[rel] = [t_in.index(tag) for tag in s_in]

    # LSTM hidden unit selection
    lstm_hid: Dict[str, Tuple[List[int], List[int]]] = {}
    for node in gm_s.graph.nodes:
        if node.op == "call_module" and isinstance(gm_s.get_submodule(node.target), LSTMModule):
            rel = _strip_net_prefix(str(node.target))
            m_s = student_net.get_submodule(rel)
            H_s = m_s.lstm.hidden_size
            scores = (n_lstm_hidden_scores or {}).get(rel)
            m_t = teacher_net.get_submodule(rel)
            H_t = m_t.lstm.hidden_size
            if H_s == H_t:
                f_idx, b_idx = list(range(H_t)), list(range(H_t))
            elif scores is not None and scores.shape[0] == 2 * H_t:
                hf = scores[:H_t]
                hb = scores[H_t:]
                f_idx = sorted(torch.argsort(hf, descending=True)[:H_s].tolist())
                b_idx = sorted(torch.argsort(hb, descending=True)[:H_s].tolist())
            else:
                # fallback: L2 norm of hidden-to-hidden weights
                wh_f = m_t.lstm.weight_hh_l0.detach().abs().sum(1).reshape(4, H_t).sum(0)
                wh_b = m_t.lstm.weight_hh_l0_reverse.detach().abs().sum(1).reshape(4, H_t).sum(0)
                f_idx = sorted(torch.argsort(wh_f, descending=True)[:H_s].tolist())
                b_idx = sorted(torch.argsort(wh_b, descending=True)[:H_s].tolist())
            lstm_hid[rel] = (f_idx, b_idx)

    plan = PrunePlan(out_idx=out_idx_map_rel, lstm_hid=lstm_hid)
    plan._in_idx = in_idx_map  # type: ignore[attr-defined]
    return plan


@torch.no_grad()
def apply_prune_plan(teacher_net, student_net, plan: PrunePlan) -> None:
    in_idx_map = plan._in_idx  # type: ignore[attr-defined]
    for rel, out_idx in plan.out_idx.items():
        ms = student_net.get_submodule(rel)
        mt = teacher_net.get_submodule(rel)
        dev = mt.conv[0].weight.device if isinstance(ms, Conv2DBNActiv) else mt.weight.device
        oi = torch.tensor(out_idx, dtype=torch.long, device=dev)
        ii = torch.tensor(in_idx_map[rel], dtype=torch.long, device=dev)
        if isinstance(ms, nn.Conv2d):
            w = mt.weight.index_select(0, oi).index_select(1, ii)
            ms.weight.copy_(w)
            if ms.bias is not None and mt.bias is not None:
                ms.bias.copy_(mt.bias.index_select(0, oi))
        elif isinstance(ms, Conv2DBNActiv):
            seq_s, seq_t = ms.conv, mt.conv
            seq_s[0].weight.copy_(seq_t[0].weight.index_select(0, oi).index_select(1, ii))
            for attr in ("weight", "bias", "running_mean", "running_var"):
                getattr(seq_s[1], attr).copy_(getattr(seq_t[1], attr).index_select(0, oi))

    for rel, (f_idx, b_idx) in plan.lstm_hid.items():
        ms = student_net.get_submodule(rel)
        mt = teacher_net.get_submodule(rel)
        dev = mt.lstm.weight_ih_l0.device
        ii = torch.tensor(in_idx_map[rel], dtype=torch.long, device=dev)
        # conv inside LSTMModule: output is 1 channel (keep 0), prune input channels
        ms.conv.conv[0].weight.copy_(mt.conv.conv[0].weight.index_select(1, ii))
        for attr in ("weight", "bias", "running_mean", "running_var"):
            getattr(ms.conv.conv[1], attr).copy_(getattr(mt.conv.conv[1], attr))

        H_t = mt.lstm.hidden_size
        fi = torch.tensor(f_idx, dtype=torch.long, device=dev)
        bi = torch.tensor(b_idx, dtype=torch.long, device=dev)
        rows_f = torch.cat([fi + g * H_t for g in range(4)])
        rows_b = torch.cat([bi + g * H_t for g in range(4)])

        l_s, l_t = ms.lstm, mt.lstm
        l_s.weight_ih_l0.copy_(l_t.weight_ih_l0.index_select(0, rows_f))
        l_s.weight_hh_l0.copy_(l_t.weight_hh_l0.index_select(0, rows_f).index_select(1, fi))
        l_s.bias_ih_l0.copy_(l_t.bias_ih_l0.index_select(0, rows_f))
        l_s.bias_hh_l0.copy_(l_t.bias_hh_l0.index_select(0, rows_f))

        l_s.weight_ih_l0_reverse.copy_(l_t.weight_ih_l0_reverse.index_select(0, rows_b))
        l_s.weight_hh_l0_reverse.copy_(l_t.weight_hh_l0_reverse.index_select(0, rows_b).index_select(1, bi))
        l_s.bias_ih_l0_reverse.copy_(l_t.bias_ih_l0_reverse.index_select(0, rows_b))
        l_s.bias_hh_l0_reverse.copy_(l_t.bias_hh_l0_reverse.index_select(0, rows_b))

        cols = torch.cat([fi, H_t + bi])
        # dense = Sequential(Linear, BN, ReLU)
        ms.dense[0].weight.copy_(mt.dense[0].weight.index_select(1, cols))
        ms.dense[0].bias.copy_(mt.dense[0].bias)
        for attr in ("weight", "bias", "running_mean", "running_var"):
            getattr(ms.dense[1], attr).copy_(getattr(mt.dense[1], attr))

    if hasattr(teacher_net, "aux_out") and hasattr(student_net, "aux_out"):
        if teacher_net.aux_out.weight.shape == student_net.aux_out.weight.shape:
            student_net.aux_out.weight.copy_(teacher_net.aux_out.weight)


@torch.no_grad()
def compute_conv_importance(teacher_net, specs: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Activation-RMS importance per Conv2DBNActiv output channel.

    Args:
        specs: real/imag spectrum batch (N, 2, 1025, T) on same device as teacher.
    Returns:
        dict mapping model-relative module path -> 1D importance tensor (CPU).
    """
    teacher_net.eval()
    acc: Dict[str, torch.Tensor] = {}
    hooks = []
    mods = list(teacher_net.named_modules())

    def make_hook(name):
        def hook(module, inp, out):
            # out: [N, C, H, W] -> RMS per channel
            rms = out.detach().float().pow(2).mean(dim=(0, 2, 3)).sqrt().cpu()
            if name in acc:
                acc[name] = acc[name] + rms
            else:
                acc[name] = rms
        return hook

    for name, m in mods:
        if isinstance(m, Conv2DBNActiv):
            hooks.append(m.register_forward_hook(make_hook(name)))
    wrap = MaskExport(teacher_net).to(next(teacher_net.parameters()).device).eval()
    with torch.no_grad():
        for i in range(0, specs.size(0), 4):
            batch = specs[i:i + 4].to(next(teacher_net.parameters()).device)
            wrap(batch)
    for h in hooks:
        h.remove()
    n_batches = (specs.size(0) + 3) // 4
    return {k: v / n_batches for k, v in acc.items()}
