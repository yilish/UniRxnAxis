from torch import nn
import torch
import torch.nn.functional as F
import math
import pdb
import os
from torch.nn import MultiheadAttention
from torch.distributions.multinomial import Multinomial

MAX_BONDS = 6
MAX_DIFF = 4

class PositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings55 have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/dim))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/dim))
        \text{where pos is the word position and i is the embed idx)
    Args:
        dim: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=5000).
    """
    def __init__(self, dim, dropout=0.1, max_len = 512):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.pe = nn.Parameter(pe) # trainable

    def forward(self, l):
        r"""
        returns the additive embedding, notice that addition isnot done in this function
        input shape [l, b, ...] outputshape [l, 1, dim]
        """
        tmp = self.pe[:l, :]
        return self.dropout(tmp)

class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, 4*dim, 1)
        self.conv2 = nn.Conv1d(4*dim, dim, 1)
        self.conv3 = nn.Conv1d(dim, 4*dim, 1)
        self.conv4 = nn.Conv1d(4*dim, dim, 1)
        self.conv5 = nn.Conv1d(dim, dim, 1)
        
    def forward(self, x):
        inter = self.conv1(x)
        inter = F.relu(inter)
        inter = self.conv2(inter)
        x = x + inter
        
        inter = self.conv3(x)
        inter = F.relu(inter)
        inter = self.conv4(inter)
        x = x + inter
        
        return self.conv5(x)

    
    
class AtomEncoder(nn.Module):
    """Embeds atom features only: element, charge, aroma. No graph construction (H5 provides src_bond/tgt_bond)."""
    def __init__(self, ntoken, dim, dropout=0.1, rank=0):
        super().__init__()
        self.position_embedding = PositionalEncoding(dim, dropout=dropout)
        self.element_embedding = nn.Embedding(ntoken, dim)
        self.charge_embedding = nn.Embedding(13, dim)  # [-6, +6]
        self.aroma_embedding = nn.Embedding(2, dim)
        self.rank = rank
        self.mlp = MLP(dim)

    def forward(self, element, aroma, charge, bond=None):
        """
        element: [B, L] long — element index
        aroma:   [B, L] long or bool — aromaticity
        charge:  [B, L] long — formal charge in [-6, +6]
        bond:    [B, L, L] int8/float optional — adjacency matrix with bond orders (0-3)
        Returns: [L, B, dim]
        """
        b, l = element.shape
        element = element.transpose(1, 0).long()
        embedding = self.element_embedding(element)

        position_embedding = self.position_embedding(l)
        embedding = embedding + position_embedding

        aroma_t = aroma.transpose(1, 0)
        if aroma_t.dtype == torch.bool:
            aroma_t = aroma_t.long()
        embedding = embedding + self.aroma_embedding(aroma_t)

        charge_t = charge.transpose(1, 0).long() + 6
        embedding = embedding + self.charge_embedding(charge_t)

        message = self.mlp(embedding.permute(1, 2, 0)).permute(2, 0, 1)  # [L, B, dim]
        if bond is not None:
            # 1-hop bond message passing (mirrors legacy AtomEncoder).
            # adj[b, k, l] = bond order between atoms k and l (0 = no bond).
            adj = bond.float().to(message.dtype)          # [B, L, L]
            eye = torch.eye(l, device=adj.device, dtype=adj.dtype)
            adj = adj * (1 - eye)                         # remove self-loops
            graph_msg = torch.einsum("lbd,bkl->kbd", message, adj)  # [L, B, dim]
            embedding = embedding + graph_msg
        else:
            embedding = embedding + message
        return embedding


class BondDecoder(nn.Module):
    """Predicts tgt_bond (or delta_B) from node embeddings.

    Compared to the legacy one-layer variant, this version uses deeper inc/dec
    branches (stacked attention + feed-forward residual blocks) and fuses
    multi-layer attention maps for richer pairwise bond modelling.
    """

    class _BranchBlock(nn.Module):
        def __init__(self, dim, ff_mult=2):
            super().__init__()
            self.q_proj = nn.Conv1d(dim, dim, 1)
            self.k_proj = nn.Conv1d(dim, dim, 1)
            self.v_proj = nn.Conv1d(dim, dim, 1)
            self.attn = MultiheadAttention(dim, MAX_DIFF)
            self.attn_out = nn.Conv1d(dim, dim, 1)
            self.norm1 = nn.LayerNorm(dim)
            hidden = max(dim, int(ff_mult) * dim)
            self.ff = nn.Sequential(
                nn.Conv1d(dim, hidden, 1),
                nn.SiLU(),
                nn.Conv1d(hidden, dim, 1),
            )
            self.norm2 = nn.LayerNorm(dim)

        def forward(self, x_bdl, key_padding_mask):
            # x_bdl: [B, D, L], key_padding_mask: [B, L] (True=padding)
            q = self.q_proj(x_bdl).permute(2, 0, 1)  # [L, B, D]
            k = self.k_proj(x_bdl).permute(2, 0, 1)
            v = self.v_proj(x_bdl).permute(2, 0, 1)
            attn_out, attn_w = self.attn(
                q, k, v,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=True,
            )  # attn_w: [B, L, L]

            x = x_bdl + self.attn_out(attn_out.permute(1, 2, 0))
            x = self.norm1(x.permute(0, 2, 1)).permute(0, 2, 1)
            x = x + self.ff(x)
            x = self.norm2(x.permute(0, 2, 1)).permute(0, 2, 1)
            return x, attn_w

    class _Branch(nn.Module):
        def __init__(self, dim, depth=3, ff_mult=2):
            super().__init__()
            self.blocks = nn.ModuleList([
                BondDecoder._BranchBlock(dim, ff_mult=ff_mult)
                for _ in range(max(1, int(depth)))
            ])
            # Fuse per-layer attention maps [B, depth, L, L] -> [B, 1, L, L].
            fuse_hidden = max(8, len(self.blocks) * 2)
            self.map_fuser = nn.Sequential(
                nn.Conv2d(len(self.blocks), fuse_hidden, 1),
                nn.SiLU(),
                nn.Conv2d(fuse_hidden, 1, 1),
            )
            # Also route gradients through the final branch state x (value/FF path),
            # instead of relying on attention maps only.
            pair_rank = max(16, dim // 8)
            self.value_proj = nn.Conv1d(dim, pair_rank, 1)
            self.value_pair_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
            # Stabilize deep-branch startup: keep initial delta_B close to zero
            # so training begins from the src_bond prior instead of exploding.
            nn.init.normal_(self.map_fuser[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.map_fuser[-1].bias)

        def forward(self, x_bdl, key_padding_mask):
            attn_maps = []
            x = x_bdl
            for blk in self.blocks:
                x, attn_w = blk(x, key_padding_mask=key_padding_mask)
                attn_maps.append(attn_w)
            maps = torch.stack(attn_maps, dim=1)  # [B, depth, L, L]
            attn_logits = self.map_fuser(maps).squeeze(1)  # [B, L, L]

            value_feat = self.value_proj(x).permute(0, 2, 1)  # [B, L, R]
            if key_padding_mask is not None:
                valid = (~key_padding_mask).unsqueeze(-1).to(value_feat.dtype)
                value_feat = value_feat * valid
            value_pair = torch.einsum("blr,bkr->blk", value_feat, value_feat)
            value_pair = value_pair / math.sqrt(max(1, value_feat.shape[-1]))
            value_pair = torch.tanh(value_pair)

            scale = self.value_pair_scale.to(dtype=attn_logits.dtype)
            return attn_logits + scale * value_pair  # [B, L, L]

    def __init__(self, dim, rank=0, branch_depth=3, branch_ff_mult=2):
        super().__init__()
        self.inc_branch = BondDecoder._Branch(
            dim=dim,
            depth=branch_depth,
            ff_mult=branch_ff_mult,
        )
        self.dec_branch = BondDecoder._Branch(
            dim=dim,
            depth=branch_depth,
            ff_mult=branch_ff_mult,
        )
        self.rank = rank

    def forward(
        self,
        molecule_embedding,
        src_bond,
        src_mask,
        tgt_bond=None,
        tgt_mask=None,
        return_logits=False,
        core_mask=None,
        dummy_mask=None,
        return_partition_losses=False,
    ):
        """
        molecule_embedding: [L, B, dim]
        src_bond / tgt_bond: [B, L, L] int8 (from H5; 0–4 bond type, 0 = no bond)
        src_mask / tgt_mask: [B, L] bool, True = padding
        """
        l, b, dim = molecule_embedding.shape
        molecule_embedding = molecule_embedding.permute(1, 2, 0)  # [b, dim, l]

        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        inc = self.inc_branch(molecule_embedding, key_padding_mask=src_mask_bool)
        dec = self.dec_branch(molecule_embedding, key_padding_mask=src_mask_bool)
        src_pair_mask = torch.einsum("bl,bk->blk", (~src_mask_bool).float(), (~src_mask_bool).float())

        # Residual bond prediction: delta_B is the model-predicted change from src_bond.
        # Do not mask by src_pair_mask here, so retro training can supervise src-dummy
        # positions (dummy-dummy and dummy-backbone) when they are valid in target.
        # Keep residual within a physically meaningful range [-MAX_DIFF, MAX_DIFF].
        delta_B = torch.tanh(inc - dec) * MAX_DIFF

        # Use src_bond matrix directly (no dynamic construction). [B, L, L] int8 -> float
        src_weight = src_bond.float().to(molecule_embedding.dtype)
        predicted_tgt_bond = src_weight + delta_B
        predicted_tgt_bond = (predicted_tgt_bond + predicted_tgt_bond.permute(0, 2, 1)) / 2

        if return_logits:
            return predicted_tgt_bond
        if tgt_bond is None:
            # Inference: round to bond type 0–4
            pred_bond = torch.clamp(predicted_tgt_bond.round(), 0, 4)
            pred_bond = (pred_bond * src_pair_mask).to(torch.int8)  # zero out global padded pairs
            return pred_bond

        # Training: supervise residuals directly (delta target = tgt - src).
        tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
        tgt_pair_mask = torch.einsum("bl,bk->blk", (~tgt_mask_bool).float(), (~tgt_mask_bool).float())
        tgt_weight = tgt_bond.float().to(predicted_tgt_bond.dtype) * tgt_pair_mask
        delta_target = tgt_weight - src_weight
        # Supervise all target-valid pairs, including src-dummy↔src-dummy and
        # src-dummy↔src-backbone in retro mode.
        # Asymmetric weighting: penalise missed real bonds 10× more than false positives
        # to counter the "sea of zeros" problem (99% of the adjacency matrix is zero).
        positive_bond_mask = (tgt_weight > 0).float()
        weight_matrix = 1.0 # + positive_bond_mask * 1.0  # 1× for zeros, 10× for real bonds
        error = (delta_B - delta_target) ** 2 * tgt_pair_mask * weight_matrix
        loss = error.sum(dim=(1, 2))
        out = {"bond_loss": loss}

        # Optional bond-loss partitioning for diagnostics:
        #   cc: core-core, cd: core-dummy (both directions), dd: dummy-dummy.
        # Masks are expected as [B, L] with True=belongs to set.
        if return_partition_losses and core_mask is not None and dummy_mask is not None:
            core_mask_bool = core_mask.bool() if core_mask.dtype != torch.bool else core_mask
            dummy_mask_bool = dummy_mask.bool() if dummy_mask.dtype != torch.bool else dummy_mask
            core_f = core_mask_bool.float()
            dummy_f = dummy_mask_bool.float()

            cc_pair = torch.einsum("bl,bk->blk", core_f, core_f)
            cd_pair = (
                torch.einsum("bl,bk->blk", core_f, dummy_f)
                + torch.einsum("bl,bk->blk", dummy_f, core_f)
            )
            dd_pair = torch.einsum("bl,bk->blk", dummy_f, dummy_f)

            out["bond_loss_cc"] = (error * cc_pair).sum(dim=(1, 2))
            out["bond_loss_cd"] = (error * cd_pair).sum(dim=(1, 2))
            out["bond_loss_dd"] = (error * dd_pair).sum(dim=(1, 2))
            out["bond_loss_dd_pos"] = (error * dd_pair * positive_bond_mask).sum(dim=(1, 2))

        return out


from torch.nn.modules import TransformerEncoder, TransformerEncoderLayer
from torch.nn.modules import TransformerDecoder, TransformerDecoderLayer

from torch import nn
import torch
import torch.nn.functional as F
import math
import pdb
import os
# from transformers import AutoModel

class MoleculeEncoder(nn.Module):
    """Encoder for fixed-length (N_MAX=128) atom sequences. Uses src_key_padding_mask from ~loss_mask (False=valid, True=padding)."""
    def __init__(self, ntoken, dim, nhead, nlayer, dropout, rank, args):
        super().__init__()
        self.args = args
        self.atom_encoder = AtomEncoder(ntoken, dim, dropout=dropout, rank=rank)
        layer = TransformerEncoderLayer(dim, nhead, dim, dropout)
        self.transformer_encoder = TransformerEncoder(layer, nlayer)

    def forward(self, element, aroma, charge, mask, src_bond=None, _attn_bias=None):
        """
        element: [B, L] long
        aroma:   [B, L] long or bool
        charge:  [B, L] long
        mask:    [B, L] bool, True = padding (src_key_padding_mask convention)
        src_bond: [B, N_MAX, N_MAX] optional, for future edge/SPD bias
        _attn_bias: optional [B, nhead, L, L] additive attention bias
        Returns: [L, B, dim]
        """
        embedding = self.atom_encoder(element, aroma, charge, bond=src_bond)
        encoder_output = self.transformer_encoder(embedding, src_key_padding_mask=mask)
        return encoder_output


class VariationalEncoder(nn.Module):
    def __init__(self, dim, nhead, nlayer, dropout, rank=0):
        super().__init__()
        layer = TransformerDecoderLayer(dim, nhead, dim, dropout)
        self.transformer_decoder = TransformerDecoder(layer, nlayer)
        self.head = nn.Linear(dim, 2*dim)

    def KL(self, posterior):
        # prior is standard gaussian distribution
        mu, logsigma = posterior['mu'], posterior['logsigma']
        # no matter what shape
        logvar = logsigma*2
        loss = 0.5 * torch.sum(mu * mu+ torch.exp(logvar) - 1 - logvar, 1)
        return loss

    def forward(self, src, src_mask, tgt, tgt_mask):
        """
        src, tgt [L, b, dim]
        src_mask, tgt_mask, [B, L]
        """
        l, b, dim = src.shape
        src_mask, tgt_mask = src_mask.permute(0, 1), tgt_mask.permute(0, 1)
        decoder_output = self.transformer_decoder(src, tgt,
                                                  memory_key_padding_mask=tgt_mask, tgt_key_padding_mask=src_mask).permute(1, 2, 0)
        # [L, B, dim] to [B, dim, L]
        tmp = decoder_output * (1-src_mask.float().unsqueeze(1))
        tmp = tmp.mean(dim=2)
        # [B, dim]
        posterior = self.head(tmp)
        result = {}
        result['mu'] = posterior[:, 0:dim]
        result['logsigma'] = posterior[:, dim:]
        return result, self.KL(result)

class MoleculeDecoder(nn.Module):
    """Decoder for fixed N_MAX=128. Uses src_key_padding_mask (True=padding). Optional attn_bias for future edge/SPD bias."""
    def __init__(
        self,
        vae,
        dim,
        nhead,
        nlayer,
        dropout,
        rank=0,
        args=None,
        ntoken=128,
        bond_decoder_depth=3,
        bond_decoder_ff_mult=2,
    ):
        super().__init__()
        layer = TransformerEncoderLayer(dim, nhead, dim, dropout)
        self.transformer_encoder = TransformerEncoder(layer, nlayer)
        self.latent_head = nn.Linear(dim, dim)
        self.bond_decoder = BondDecoder(
            dim,
            rank,
            branch_depth=max(1, int(bond_decoder_depth)),
            branch_ff_mult=max(1, int(bond_decoder_ff_mult)),
        )
        self.element_head = nn.Linear(dim, ntoken)
        self.charge_head = nn.Conv1d(dim, 13, 1)  # -6 to +6
        self.aroma_head = nn.Conv1d(dim, 1, 1)
        self.vae = vae
        self.rank = rank
        self.args = args

    def forward(
        self,
        src,
        src_bond,
        src_mask,
        latent,
        tgt_bond,
        tgt_aroma,
        tgt_charge,
        tgt_mask,
        loss_mask=None,
        tgt_element=None,
        _attn_bias=None,
    ):
        # TODO: Implement Edge Type Encoding / SPD bias using src_bond and _attn_bias
        l, b, dim = src.size()
        if self.vae and latent is not None:
            tmp = torch.randn(b, dim, device=src.device, dtype=src.dtype)
            latent = tmp * latent["logsigma"].exp() + latent["mu"]
            latent = self.latent_head(latent)
            src = src + latent.unsqueeze(0).expand(l, b, dim)

        # Global mask: a position is padding ONLY if it is empty in BOTH src and tgt.
        # In retro mode src-dummy slots (leaving groups) appear empty in src but real in tgt,
        # so they must NOT be masked — otherwise the transformer silences them and they receive
        # no gradient.
        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
        global_mask = src_mask_bool & tgt_mask_bool  # True only when padding in both src and tgt

        encoder_output = self.transformer_encoder(src, src_key_padding_mask=global_mask)
        result = self.bond_decoder(encoder_output, src_bond, global_mask, tgt_bond, tgt_mask)

        # Node-valid mask (exclude global N_MAX padding).
        tgt_valid = (~tgt_mask).float()  # [B, L], 1 if valid

        # Element logits are produced directly from sequence output: [L, B, ntoken].
        # Convert to [B, ntoken, L] for CrossEntropyLoss.
        element_logit = self.element_head(encoder_output).permute(1, 2, 0)
        CE = nn.CrossEntropyLoss(reduction="none")
        if tgt_element is not None:
            element_nll = CE(element_logit, tgt_element.long())

            # Supervise element prediction only on "hallucinated" positions:
            # source is EMPTY (dummy) but target is a real atom.
            # In retro training (after src/tgt swap): src=Product, tgt=Reactant,
            # so this mask isolates exactly the product-side dummy atoms to fill.
            src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
            tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
            element_supervise_mask = (src_mask_bool & (~tgt_mask_bool)).float()

            # Per-sample masked mean keeps scale stable when #dummy nodes varies.
            denom = element_supervise_mask.sum(dim=1).clamp_min(1.0)
            result["element_loss"] = (element_nll * element_supervise_mask).sum(dim=1) / denom
        else:
            # Keep key shape consistent when caller does not provide tgt_element.
            result["element_loss"] = torch.zeros(b, device=src.device, dtype=src.dtype)

        encoder_output = encoder_output.permute(1, 2, 0)  # [B, dim, L]

        aroma_logit = self.aroma_head(encoder_output)
        BCE = nn.BCEWithLogitsLoss(reduction="none")
        tgt_aroma = tgt_aroma.bool().float() if tgt_aroma.dtype != torch.bool else tgt_aroma.float()
        aroma_logit = aroma_logit.squeeze(1)
        aroma_loss = BCE(aroma_logit, tgt_aroma) * tgt_valid
        result["aroma_loss"] = aroma_loss.sum(dim=1)

        charge_logit = self.charge_head(encoder_output)
        tgt_charge = tgt_charge.long() + 6
        charge_loss = CE(charge_logit, tgt_charge) * tgt_valid
        result["charge_loss"] = charge_loss.sum(dim=1)
        # Keep pred_loss as structure/property loss only; FlowNERFModel decides
        # whether to include element_loss based on direction.
        result["pred_loss"] = (
            result["bond_loss"]
            + result["aroma_loss"]
            + result["charge_loss"]
        )
        return result

    def forward_logits(self, src_embedding, src_bond, padding_mask, temperature=1):
        return self.sample(src_embedding, src_bond, padding_mask, temperature=temperature, return_logits=True)

    def sample(self, src_embedding, src_bond, padding_mask, temperature=1, return_logits=False, tgt_mask=None):
        """Decode to bond [B, L, L], aroma, charge, and element. Sequence length fixed at 128.

        tgt_mask: optional [B, L] bool.  When provided (e.g. teacher-forced retro sampling),
                  global_mask = padding_mask & tgt_mask so that src-dummy slots that are real
                  in tgt remain visible.  When None, fall back to padding_mask.
        """
        l, b, dim = src_embedding.shape
        if self.vae:
            latent = torch.randn(1, b, dim, device=src_embedding.device, dtype=src_embedding.dtype) * temperature
            latent = self.latent_head(latent.squeeze(0))
            src_embedding = src_embedding + latent.unsqueeze(0)

        # During retro inference we may not know tgt_mask; use padding_mask alone.
        # When tgt_mask IS available apply the same global-mask logic as forward().
        if tgt_mask is not None:
            src_mask_bool = padding_mask.bool() if padding_mask.dtype != torch.bool else padding_mask
            tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
            attn_mask = src_mask_bool & tgt_mask_bool
        else:
            attn_mask = padding_mask

        encoder_output = self.transformer_encoder(src_embedding, src_key_padding_mask=attn_mask)
        if return_logits:
            return self.bond_decoder(encoder_output, src_bond, attn_mask, return_logits=True)
        bond = self.bond_decoder(encoder_output, src_bond, attn_mask)
        result = {"bond": bond}
        pred_element = torch.argmax(self.element_head(encoder_output), dim=-1).permute(1, 0).long()
        result["pred_element"] = pred_element
        result["element"] = pred_element

        encoder_output = encoder_output.permute(1, 2, 0)  # [B, dim, L]
        aroma_logit = self.aroma_head(encoder_output)     # [B, 1, L]
        result["aroma"] = (aroma_logit.squeeze(1) > 0).long()
        result["charge"] = (torch.argmax(self.charge_head(encoder_output), dim=1) - 6).long()
        return result


class ActionEncoder(nn.Module):
    def __init__(self, dim, nhead=8, nlayer=4, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.action_embedding = nn.Embedding(1000, dim)  # 词表大小设为100
        layer = TransformerEncoderLayer(dim, nhead, dim, dropout)
        self.transformer_encoder = TransformerEncoder(layer, nlayer)
        # self.mol_encoder = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct", deterministic_eval=True, trust_remote_code=True)
        def dummy_warn_if_padding_and_no_attention_mask(self, *args, **kwargs):
            pass
        self.mol_encoder.warn_if_padding_and_no_attention_mask = dummy_warn_if_padding_and_no_attention_mask
        self.mol_linear = nn.Linear(768, dim)
    def forward(self, tokenized_actions, molecular_tokens=None):
        # tokenized_actions: [batch_size, seq_len]
        seq_len = tokenized_actions.size(1)
        if molecular_tokens is not None:
            N = len(molecular_tokens)
        else:
            N = 0
            
        # 生成position encoding
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.dim, 2).float() * (-math.log(10000.0) / self.dim))
        pos_embedding = torch.zeros(seq_len, self.dim).to(tokenized_actions.device)
        pos_embedding[:, 0::2] = torch.sin(position * div_term)
        pos_embedding[:, 1::2] = torch.cos(position * div_term)
        
        # 获取action embedding并添加位置编码
        # [batch_size, seq_len, dim]
        embedding = self.action_embedding(tokenized_actions)
        
        if molecular_tokens is not None and N > 0:
            # 处理每个batch的分子tokens
            all_embeddings = []
            mol_counts = []
            
            for tokens in molecular_tokens:
                # 将当前batch的所有tokens堆叠在一起
                batch_tokens = torch.cat([t if t.dim() == 2 else t.unsqueeze(0) for t in tokens], dim=0)
                
                # 一次性获取这个batch的所有embeddings
                with torch.no_grad():
                    batch_outputs = self.mol_encoder(batch_tokens)
                batch_embeddings = self.mol_linear(batch_outputs.pooler_output)
                
                all_embeddings.append(batch_embeddings)
                mol_counts.append(len(tokens))
            
            # 合并所有batch的embeddings
            all_mol_embeddings = torch.cat(all_embeddings, dim=0)
            mol_counts = torch.tensor(mol_counts, device=tokenized_actions.device)
            
            # 创建batch索引和token索引
            batch_indices = torch.arange(N, device=tokenized_actions.device).repeat_interleave(mol_counts)
            token_indices = torch.cat([torch.arange(count.item(), device=tokenized_actions.device) 
                                     for count in mol_counts])
            
            # 创建一个大的mask矩阵 [batch_size, seq_len, num_mols]
            token_values = token_indices.unsqueeze(0).unsqueeze(0) + 4  # [1, 1, num_mols]
            token_matches = (tokenized_actions.unsqueeze(-1) == token_values)  # [batch_size, seq_len, num_mols]
            batch_mask = torch.arange(N, device=tokenized_actions.device).unsqueeze(-1) == batch_indices
            
            # 使用爱因斯坦求和来更新embedding
            mol_contribution = torch.einsum('bsm,bm,md->bsd',
                                          token_matches.float(),
                                          batch_mask.float(),
                                          all_mol_embeddings)
            
            # 更新embedding，只在有匹配的位置
            has_match = token_matches.any(dim=-1)
            embedding = torch.where(has_match.unsqueeze(-1), mol_contribution, embedding)
        
        # 转换维度顺序以适应transformer
        embedding = embedding.transpose(0, 1)
        
        # 通过transformer
        output = self.transformer_encoder(embedding)
        output = output.mean(dim=0).unsqueeze(0)
        return output


class MoleculeVAE(nn.Module):
    """Simple wrapper: Encoder + Decoder for H5 pipeline (N_MAX=128, no VAE/action/solvent/catalyst)."""
    def __init__(
        self,
        args,
        ntoken,
        dim=128,
        nlayer=8,
        nhead=8,
        dropout=0.1,
        bond_decoder_depth=3,
        bond_decoder_ff_mult=2,
    ):
        super().__init__()
        self.args = args
        self.rank = getattr(args, "local_rank", 0)
        self.M_encoder = MoleculeEncoder(ntoken, dim, nhead, nlayer, dropout, self.rank, args)
        self.M_decoder = MoleculeDecoder(
            False,
            dim,
            nhead,
            nlayer,
            dropout,
            self.rank,
            args,
            ntoken=ntoken,
            bond_decoder_depth=bond_decoder_depth,
            bond_decoder_ff_mult=bond_decoder_ff_mult,
        )
            
    def encode(
        self,
        tensors,
        which: str = "src",
        mask_mode: str = "default",
        dummy_slots: int = 20,
    ):
        """
        Encode src or tgt graph. H5 batch: src_element, tgt_element, src_aroma, tgt_aroma, etc.
        mask derived from element==0 when missing.

        Returns:
          - encoder_output [L, B, D]
          - canonical structural mask [B, L] (raw element-based padding mask)

        Note:
          ``mask_mode`` only changes the key-padding mask used INSIDE encoder
          attention. We intentionally return the canonical raw mask so downstream
          loss partitioning (core/dummy/null) remains semantically stable.
        """
        if which == "src":
            elem = tensors["src_element"]
            aroma = tensors["src_aroma"]
            charge = tensors["src_charge"]
            mask = tensors.get("src_mask")
            bond = tensors.get("src_bond")
        elif which == "tgt":
            elem = tensors["tgt_element"]
            aroma = tensors["tgt_aroma"]
            charge = tensors["tgt_charge"]
            mask = tensors.get("tgt_mask")
            bond = tensors.get("tgt_bond")
        else:
            raise ValueError(f"encode(which=...) must be 'src' or 'tgt', got {which}")

        elem = elem.long()
        charge = charge.long()
        aroma = aroma.long() if aroma.dtype != torch.bool else aroma.long()
        if mask is None:
            mask = (elem == 0)
        mask = mask.bool() if mask.dtype != torch.bool else mask
        mode = str(mask_mode or "default").lower()
        if mode in {"default", "src", "raw"}:
            enc_mask = mask
        elif mode in {"all", "unmask", "full", "none"}:
            enc_mask = torch.zeros_like(mask, dtype=torch.bool)
        elif mode in {"nplus20", "n+20"}:
            bsz, seqlen = mask.shape
            n_lens = (~mask).sum(dim=1)
            eval_lens = (n_lens + int(dummy_slots)).clamp_max(seqlen)
            idx = torch.arange(seqlen, device=mask.device).unsqueeze(0).expand(bsz, seqlen)
            enc_mask = idx >= eval_lens.unsqueeze(1)
        else:
            raise ValueError(f"Unknown encode mask_mode={mask_mode}")

        enc = self.M_encoder(elem, aroma, charge, enc_mask, src_bond=bond)
        return enc, mask

    def decode(self, src_enc, tensors):
        """Run decoder on src_enc; tensors provide src_bond, src_mask, tgt_* for losses."""
        src_bond = tensors["src_bond"]
        src_mask = tensors.get("src_mask")
        if src_mask is None and "src_element" in tensors:
            src_mask = (tensors["src_element"] == 0)
        tgt_bond = tensors["tgt_bond"]
        tgt_aroma = tensors["tgt_aroma"]
        tgt_charge = tensors["tgt_charge"]
        tgt_element = tensors.get("tgt_element")
        tgt_mask = tensors.get("tgt_mask")
        if tgt_mask is None and "tgt_element" in tensors:
            tgt_mask = (tensors["tgt_element"] == 0)
        tgt_mask = tgt_mask.bool() if tgt_mask is not None and tgt_mask.dtype != torch.bool else tgt_mask

        result = self.M_decoder(
            src_enc,
            src_bond,
            src_mask,
            latent=None,
            tgt_bond=tgt_bond,
            tgt_aroma=tgt_aroma,
            tgt_charge=tgt_charge,
            tgt_mask=tgt_mask,
            loss_mask=tensors.get("loss_mask"),
            tgt_element=tgt_element,
        )
        result["loss"] = result["pred_loss"]
        return result

    def forward(self, mode, tensors):
        """Legacy forward. H5-only: use encode() + decode() or M_encoder + M_decoder directly."""
        elem_src = tensors.get("src_element", tensors.get("element"))
        aroma_src = tensors.get("src_aroma")
        charge_src = tensors.get("src_charge")
        mask_src = tensors.get("src_mask")
        if mask_src is None:
            mask_src = (elem_src == 0)
        src = self.M_encoder(elem_src.long(), aroma_src, charge_src,
                             mask_src.bool() if mask_src.dtype != torch.bool else mask_src,
                             src_bond=tensors.get("src_bond"))

        if mode == "train":
            result = self.M_decoder(
                src,
                tensors["src_bond"],
                mask_src,
                latent=None,
                tgt_bond=tensors["tgt_bond"],
                tgt_aroma=tensors["tgt_aroma"],
                tgt_charge=tensors["tgt_charge"],
                tgt_mask=tensors.get("tgt_mask", (tensors["tgt_element"] == 0)),
                loss_mask=tensors.get("loss_mask"),
                tgt_element=tensors.get("tgt_element"),
            )
            result["loss"] = result["pred_loss"]
            return result
        if mode == "sample":
            return self.M_decoder.sample(
                src,
                tensors["src_bond"],
                mask_src,
                temperature=1.0,
            )
        return None
