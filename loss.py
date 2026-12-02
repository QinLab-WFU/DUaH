import torch
import torch.nn.functional as F
from torch import nn


class ProxyNCAMod(nn.Module):
    def __init__(self, nb_classes, sz_embedding, scale=1):
        super().__init__()
        self.scale = scale

        # initialize proxies s.t. norm of each proxy ~1 through div by 8
        # i.e. proxies.norm(2, dim=1)) should be close to [1,1,...,1]
        self.proxies = nn.Parameter(torch.randn(nb_classes, sz_embedding) / 8)

    def forward(self, X, V, T):
        X_mu = X
        X_var = V

        P_mu = self.proxies  # s
        # P_mu = F.normalize(self.proxies) # no better
        P_var = torch.zeros_like(P_mu).to(P_mu.device)  # u

        D_mu = torch.cdist(X_mu, P_mu) ** 2
        D_var = torch.cdist(X_var, P_var) ** 2

        # B x K, C x K -> B x C
        D = D_mu * torch.exp(-torch.div(D_var + 4, 5 * D_mu))
        exp = F.softmax(-D * self.scale, dim=1)
        exp = torch.sum(exp * T, dim=1)  # <- like NCA!
        non_zero = exp != 0
        loss = -torch.log(exp[non_zero]).mean()
        return loss


class ProxyAnchorMod(nn.Module):
    def __init__(self, nb_classes, sz_embed, alpha=32, delta=0.1):
        super().__init__()

        # Proxy Initialization
        self.proxies = nn.Parameter(torch.randn(nb_classes, sz_embed))
        nn.init.kaiming_normal_(self.proxies, mode="fan_out")

        self.nb_classes = nb_classes
        self.sz_embed = sz_embed
        self.delta = delta
        self.alpha = alpha

    def fwd_old(self, X, V, T):
        P = self.proxies

        X_mu = X
        X_var = V
        P_mu = P
        P_var = torch.zeros_like(P_mu).to(P.device)
        cos_ori = F.linear(F.normalize(X_mu), F.normalize(P_mu))
        sq_X = torch.sum(torch.pow(X_mu, 2), 1, keepdim=True).expand(X_mu.size()[0], P_mu.size()[0])
        sq_P = torch.sum(torch.pow(P_mu, 2), 1).expand(X_mu.size()[0], P_mu.size()[0])
        distance_mu = sq_X + sq_P - 2 * torch.mm(X_mu, P_mu.t())
        sq_X_var = torch.sum(torch.pow(X_var, 2), 1, keepdim=True).expand(X_mu.size()[0], P_mu.size()[0])
        sq_P_var = torch.sum(torch.pow(P_var, 2), 1).expand(X_mu.size()[0], P_mu.size()[0])
        distance_var = sq_X_var + sq_P_var - 2 * torch.mm(X_var, P_var.t())
        cos = 1 - torch.mul((1 - cos_ori), torch.exp(-torch.div(distance_var + 4, 5 * distance_mu)))

        # Calcluate cosine similarity
        P_one_hot = T
        N_one_hot = 1 - P_one_hot

        pos_exp = torch.exp(-self.alpha * (cos - self.delta))
        neg_exp = torch.exp(self.alpha * (cos + self.delta))

        with_pos_proxies = torch.nonzero(P_one_hot.sum(dim=0) != 0).squeeze(
            dim=1
        )  # The set of positive proxies of data in the batch
        num_valid_proxies = len(with_pos_proxies)  # The number of positive proxies

        P_sim_sum = torch.where(P_one_hot == 1, pos_exp, torch.zeros_like(pos_exp)).sum(dim=0)
        N_sim_sum = torch.where(N_one_hot == 1, neg_exp, torch.zeros_like(neg_exp)).sum(dim=0)

        pos_term = torch.log(1 + P_sim_sum).sum() / num_valid_proxies
        neg_term = torch.log(1 + N_sim_sum).sum() / self.nb_classes
        loss = pos_term + neg_term

        return loss

    def forward(self, X, V, T):
        X_mu = X
        X_var = V

        P_mu = self.proxies
        P_var = torch.zeros_like(P_mu).to(P_mu.device)

        D_mu = torch.cdist(X_mu, P_mu) ** 2
        D_var = torch.cdist(X_var, P_var) ** 2

        # Eq. 5~6
        cos_ori = F.linear(F.normalize(X_mu), F.normalize(P_mu))
        # τ = 5, γ = 4 of Eq. 5
        cos = 1 - torch.mul((1 - cos_ori), torch.exp(-torch.div(D_var + 4, 5 * D_mu)))

        # calculate cosine similarity of Positives & Negatives
        pos_exp_all = torch.exp(-self.alpha * (cos - self.delta))
        neg_exp_all = torch.exp(self.alpha * (cos + self.delta))

        # the number of positive proxies
        n_valid_proxies = torch.any(T, dim=0).sum()

        pos_sim_sum = (pos_exp_all * T).sum(dim=0)
        neg_sim_sum = (neg_exp_all * (1 - T)).sum(dim=0)

        pos_term = torch.log(1 + pos_sim_sum).sum() / n_valid_proxies
        neg_term = torch.log(1 + neg_sim_sum).sum() / self.nb_classes

        loss = pos_term + neg_term
        return loss


if __name__ == "__main__":
    from _utils import gen_test_data

    device = "cuda:1"

    B, C, K = 4, 10, 8
    e, t, l = gen_test_data(B, C, K, device=device)
    v = torch.randn(B, K).to(device)

    # criterion = ProxyAnchorMod(C, K).to(device)
    # loss = criterion.fwd_old(e, v, l)
    # loss2 = criterion(e, v, l)
    # print(loss)
    # print(loss2)

    print(torch.cdist(e, v))
    print(torch.norm(e - v, p=2, dim=-1))
