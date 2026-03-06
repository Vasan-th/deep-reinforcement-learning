import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from cs285.infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array)."""
        # TODO: implement get_action
        # action = None

        if len(obs.shape) > 1:
            observation = obs
        else:
            observation = obs[None, :]
        
        observation = ptu.from_numpy(observation.astype(np.float32))
        with torch.inference_mode():
            if self.discrete:
                logits = self.logits_net(observation)
                distribution = distributions.Categorical(logits=logits)
            else:
                mean = self.mean_net(observation)
                std = self.logstd.exp()
                distribution = distributions.Normal(mean, std)
            action = distribution.sample()

        action_np = ptu.to_numpy(action)
        if len(obs.shape) == 1:
            action_np = action_np.squeeze(0)

        return action_np

    def forward(self, obs: torch.FloatTensor):
        """
        This function defines the forward pass of the network.  You can return anything you want, but you should be
        able to differentiate through it. For example, you can return a torch.FloatTensor. You can also return more
        flexible objects, such as a `torch.distributions.Distribution` object. It's up to you!
        """
        if self.discrete:
            # TODO: define the forward pass for a policy with a discrete action space.
            # pass
            logits = self.logits_net(obs)
            return distributions.Categorical(logits=logits)
        else:
            # TODO: define the forward pass for a policy with a continuous action space.
            # pass
            mean = self.mean_net(obs)
            std = self.logstd.exp()
            return distributions.Normal(mean, std)

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """Performs one iteration of gradient descent on the provided batch of data."""
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    # No __init__ method is added - as we don't have any additional parameters to initialize for this subclass

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """Implements the policy gradient actor update."""
        obs = ptu.from_numpy(obs)
        actions = ptu.from_numpy(actions)
        advantages = ptu.from_numpy(advantages)

        # TODO: implement the policy gradient actor update.
        # loss = None
        distribution = self(obs = obs)

        # # For discrete actions, convert actions to Long and ensure correct shape
        # if self.discrete:
        #     actions = actions.long()
        #     # Squeeze extra dimension if present
        #     if len(actions.shape) > 1:
        #         actions = actions.squeeze()

        if actions.ndim > 1 and advantages.ndim == 1:
            advantages = advantages.unsqueeze(-1)

        log_probs = distribution.log_prob(actions)
        
        loss = -(log_probs * advantages).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "Actor Loss": ptu.to_numpy(loss),
        }
