'''
XLA_FLAGS='--xla_gpu_autotune_level=0' uv run scripts/serve_policy_dual.py \
  --port 8000 \
  --default-route right \
  --left-policy.config=pi05_Agilex_Cobot_Magic_collect_cups_right_0527_lora_base_mirrored \
  --left-policy.dir=checkpoints/test_0604/pi05_Agilex_Cobot_Magic_collect_cups_right_0527_lora_base_mirrored/pi05_test/20000 \
  --right-policy.config=pi05_Agilex_Cobot_Magic_collect_cups_right_0527_lora_base \
  --right-policy.dir=checkpoints/test_0529/pi05_Agilex_Cobot_Magic_collect_cups_right_0527_lora_base/pi05_test/20000

XLA_FLAGS='--xla_gpu_autotune_level=0' uv run scripts/serve_policy_dual.py \
  --port 8000 \
  --default-route right \
  --left-policy.config=pi05_Agilex_Put_sandwich_in_plate_with_all_0610_mirrored_high_batch \
  --left-policy.dir=checkpoints/test_0611/pi05_Agilex_Put_sandwich_in_plate_with_all_0610_mirrored_high_batch/pi05_test/20000 \
  --right-policy.config=pi05_Agilex_Put_sandwich_in_plate_with_all_0610_high_batch \
  --right-policy.dir=checkpoints/test_0610/pi05_Agilex_Put_sandwich_in_plate_with_all_0610_high_batch/pi05_test/20000
'''

import dataclasses
import logging
import socket
from typing import Literal

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    config: str
    dir: str


@dataclasses.dataclass
class Args:
    """Arguments for the dual-policy server."""

    port: int = 8000
    record: bool = False
    default_route: Literal["left", "right"] = "right"

    left_default_prompt: str | None = None
    right_default_prompt: str | None = None

    left_policy: Checkpoint = dataclasses.field(default_factory=lambda: Checkpoint(config="", dir=""))
    right_policy: Checkpoint = dataclasses.field(default_factory=lambda: Checkpoint(config="", dir=""))


def _create_policy(checkpoint: Checkpoint, *, default_prompt: str | None = None) -> _policy.Policy:
    if not checkpoint.config or not checkpoint.dir:
        raise ValueError("Both checkpoint config and dir are required.")
    return _policy_config.create_trained_policy(
        _config.get_config(checkpoint.config),
        checkpoint.dir,
        default_prompt=default_prompt,
    )


class PromptRoutedPolicy:
    """Routes requests to the left or right policy based on the prompt content."""

    def __init__(
        self,
        left_policy: _policy.Policy,
        right_policy: _policy.Policy,
        *,
        default_route: Literal["left", "right"] = "right",
    ) -> None:
        self._left_policy = left_policy
        self._right_policy = right_policy
        self._default_route = default_route
        self._metadata = {
            "router_type": "prompt_contains_left_right",
            "default_route": default_route,
            "left_policy_metadata": left_policy.metadata,
            "right_policy_metadata": right_policy.metadata,
        }

    @property
    def metadata(self) -> dict:
        return self._metadata

    def _select_route(self, obs: dict) -> Literal["left", "right"]:
        prompt = str(obs.get("prompt", "")).lower()
        has_left = "left" in prompt
        has_right = "right" in prompt

        if has_left and not has_right:
            return "left"
        if has_right and not has_left:
            return "right"
        return self._default_route

    def infer(self, obs: dict) -> dict:
        route = self._select_route(obs)
        logging.info("Routing request to %s policy. prompt=%r", route, obs.get("prompt", ""))

        if route == "left":
            result = self._left_policy.infer(obs)
        else:
            result = self._right_policy.infer(obs)

        result = dict(result)
        result["policy_route"] = route
        return result

    def reset(self) -> None:
        self._left_policy.reset()
        self._right_policy.reset()


def main(args: Args) -> None:
    left_policy = _create_policy(args.left_policy, default_prompt=args.left_default_prompt)
    right_policy = _create_policy(args.right_policy, default_prompt=args.right_default_prompt)

    policy = PromptRoutedPolicy(
        left_policy=left_policy,
        right_policy=right_policy,
        default_route=args.default_route,
    )
    policy_metadata = policy.metadata

    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records_dual")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating dual server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
