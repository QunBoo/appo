import torch
import torch.nn as nn
from torch.distributions import Categorical
from config import Config


class AttentionActor(nn.Module):
    """
    注意力 GRU Actor 网络。
    输入: (B, N, 4)
    输出: actions (B, N), log_probs (B, N)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.N = cfg.N
        self.embed_dim = cfg.embed_dim
        self.hidden_dim = cfg.hidden_dim

        # 嵌入层
        self.embed = nn.Linear(cfg.input_dim, cfg.embed_dim)

        # 编码器：2 层 GRU
        self.encoder = nn.GRU(
            input_size=cfg.embed_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=2,
            batch_first=True,
        )

        # 注意力参数
        self.W_a = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.U_a = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.v_a = nn.Linear(cfg.hidden_dim, 1, bias=False)

        # 解码器：2 层 GRU，输入拼接 [embed_t, context]
        self.decoder = nn.GRU(
            input_size=cfg.embed_dim + cfg.hidden_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=2,
            batch_first=True,
        )

        # 输出头：hidden → 2 类（0=本地, 1=卸载）
        self.output_head = nn.Linear(cfg.hidden_dim, 2)

    def forward(self, states: torch.Tensor):
        """
        states: (B, N, 4)
        返回: actions (B, N) LongTensor, log_probs (B, N) FloatTensor
        """
        B, N, _ = states.shape

        # 嵌入
        embedded = torch.tanh(self.embed(states))          # (B, N, embed_dim)

        # 编码
        enc_hidden, _ = self.encoder(embedded)             # (B, N, hidden_dim)

        # 解码器循环
        dec_hidden = None      # GRU 初始隐状态（会自动初始化为 0）
        actions_list = []
        log_probs_list = []

        # 预计算注意力的编码器项（固定）
        U_enc = self.U_a(enc_hidden)                       # (B, N, hidden_dim)

        dec_input_step = embedded[:, 0:1, :]               # 从第一个 token 开始

        for t in range(N):
            # 先做单步解码器前向：获取当前步隐状态
            embed_t = embedded[:, t:t+1, :]               # (B, 1, embed_dim)

            # 计算注意力（用上一步解码器输出的隐状态）
            if dec_hidden is None:
                # 初始解码器隐状态全零
                s_t = torch.zeros(B, 1, self.hidden_dim, device=states.device)
            else:
                # dec_hidden: (num_layers, B, hidden_dim)，取最后一层
                s_t = dec_hidden[-1:].permute(1, 0, 2)    # (B, 1, hidden_dim)

            # e_ij = v_a · tanh(W_a·s_i + U_a·h_j)
            W_s = self.W_a(s_t)                            # (B, 1, hidden_dim)
            e = self.v_a(torch.tanh(W_s + U_enc))         # (B, N, 1)
            attn = torch.softmax(e, dim=1)                 # (B, N, 1)
            context = (attn * enc_hidden).sum(dim=1, keepdim=True)  # (B, 1, hidden_dim)

            # 拼接 [embed_t, context] 作为解码器输入
            dec_input = torch.cat([embed_t, context], dim=-1)   # (B, 1, embed_dim+hidden_dim)
            dec_out, dec_hidden = self.decoder(dec_input, dec_hidden)  # (B,1,hidden_dim)

            # 输出动作概率
            logits = self.output_head(dec_out.squeeze(1))  # (B, 2)
            probs = torch.softmax(logits, dim=-1)
            dist = Categorical(probs)
            action = dist.sample()                         # (B,)
            log_prob = dist.log_prob(action)               # (B,)

            actions_list.append(action)
            log_probs_list.append(log_prob)

        actions = torch.stack(actions_list, dim=1)         # (B, N)
        log_probs = torch.stack(log_probs_list, dim=1)     # (B, N)
        return actions, log_probs

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor):
        """
        给定固定 actions，重新计算 log_probs 和 entropy（用于 PPO 更新）。
        states: (B, N, 4)
        actions: (B, N) LongTensor
        返回: log_probs_new (B, N), entropy (B, N)
        """
        B, N, _ = states.shape
        embedded = torch.tanh(self.embed(states))
        enc_hidden, _ = self.encoder(embedded)
        U_enc = self.U_a(enc_hidden)

        dec_hidden = None
        log_probs_list = []
        entropy_list = []

        for t in range(N):
            embed_t = embedded[:, t:t+1, :]

            if dec_hidden is None:
                s_t = torch.zeros(B, 1, self.hidden_dim, device=states.device)
            else:
                s_t = dec_hidden[-1:].permute(1, 0, 2)

            W_s = self.W_a(s_t)
            e = self.v_a(torch.tanh(W_s + U_enc))
            attn = torch.softmax(e, dim=1)
            context = (attn * enc_hidden).sum(dim=1, keepdim=True)

            dec_input = torch.cat([embed_t, context], dim=-1)
            dec_out, dec_hidden = self.decoder(dec_input, dec_hidden)

            logits = self.output_head(dec_out.squeeze(1))
            probs = torch.softmax(logits, dim=-1)
            dist = Categorical(probs)

            log_prob = dist.log_prob(actions[:, t])        # (B,)
            entropy = dist.entropy()                        # (B,)

            log_probs_list.append(log_prob)
            entropy_list.append(entropy)

        log_probs_new = torch.stack(log_probs_list, dim=1)  # (B, N)
        entropy_new = torch.stack(entropy_list, dim=1)       # (B, N)
        return log_probs_new, entropy_new


class CriticMLP(nn.Module):
    """
    MLP Critic 网络。
    输入: (B, N*4) 展平状态
    输出: (B, 1) 状态价值
    """

    def __init__(self, cfg: Config):
        super().__init__()
        input_size = cfg.N * cfg.input_dim
        self.net = nn.Sequential(
            nn.Linear(input_size, cfg.critic_hidden),
            nn.Tanh(),
            nn.Linear(cfg.critic_hidden, cfg.critic_hidden),
            nn.Tanh(),
            nn.Linear(cfg.critic_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N*4)
        返回: (B, 1)
        """
        return self.net(x)
