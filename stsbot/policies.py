"""Masked asymmetric PPO: public-only actor, public+private critic."""

import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


class PublicPrivateFeatures(BaseFeaturesExtractor):
    """Parameter-free concatenation with an explicit public-first layout."""

    def __init__(self, observation_space):
        if not isinstance(observation_space, spaces.Dict) or set(observation_space.spaces) != {"obs", "priv"}:
            raise ValueError("Expected exactly obs and priv observation blocks")
        public = observation_space["obs"].shape[0]
        private = observation_space["priv"].shape[0]
        super().__init__(observation_space, features_dim=public + private)

    def forward(self, observations):
        return torch.cat((observations["obs"], observations["priv"]), dim=1)


class AsymmetricMlp(nn.Module):
    def __init__(self, public_dim, private_dim, net_arch, activation_fn, device):
        super().__init__()
        self.public_dim = public_dim
        arch = net_arch if isinstance(net_arch, dict) else dict(pi=net_arch, vf=net_arch)
        def network(size, widths):
            layers = []
            for width in widths:
                layers.extend((nn.Linear(size, width), activation_fn()))
                size = width
            return nn.Sequential(*layers), size
        self.policy_net, self.latent_dim_pi = network(public_dim, arch["pi"])
        self.value_net, self.latent_dim_vf = network(public_dim + private_dim, arch["vf"])
        self.to(device)

    def forward_actor(self, features):
        return self.policy_net(features[:, :self.public_dim])

    def forward_critic(self, features):
        return self.value_net(features)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class AsymmetricMaskablePolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = PublicPrivateFeatures
        kwargs["share_features_extractor"] = True
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = AsymmetricMlp(  # pylint: disable=attribute-defined-outside-init
            self.observation_space["obs"].shape[0], self.observation_space["priv"].shape[0],
            self.net_arch, self.activation_fn, self.device)
