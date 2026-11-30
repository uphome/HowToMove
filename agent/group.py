"""Coordinate G independent MazeAgents through one batched policy.

用于 GRPO 的 group rollout：同一张 map 上采样 G 条独立轨迹，
共享一个 policy/engine，但每条轨迹有独立的 MazeAgent 和 MazeEnv 状态。

批处理只发生在策略推理：每轮把所有未结束轨迹的消息拼成一个 batch，
调用一次 policy.act_batch()；环境推进仍然是在 Python 里逐条 apply()。
"""

from __future__ import annotations

from typing import Callable

from .runtime import AgentRun, MazeAgent


class AgentGroup:
    """G 条独立轨迹，共享一个 policy/engine。

    每条轨迹有自己的 MazeAgent（位置、历史、奖励），但共享同一个
    Maze 对象（墙和 BFS 距离场只读）与 policy。每轮收集所有未结束
    agent 的消息，一次 act_batch() 得到所有动作；没有 Python 线程。

    典型用途是 GRPO 的 group sampling：同一张 map 采样 G 条轨迹，
    再用组内相对奖励计算 advantage。
    """

    def __init__(
        self,
        maze,
        policy,
        *,
        g: int = 8,
        history_window: int = 12,
        memory: int = 3,
        revisit_penalty: float = 0.0,
        episode_prefix: str = "group",
        system: str | None = None,
        on_step: Callable[[int, dict], None] | None = None,
    ):
        """初始化 G 条轨迹。

        maze 只读共享，所有 agent 复用同一份 BFS 距离场；
        g 是轨迹数（GRPO 的 group size）；
        其余参数（history_window / memory / revisit_penalty / system）
        透传给每个 MazeAgent。on_step 回调签名为 (agent_index, turn)。
        """
        if g < 1:
            raise ValueError("g must be >= 1")
        self.maze = maze
        self.policy = policy
        self.g = g
        self.on_step = on_step
        self.agents: list[MazeAgent] = []
        for i in range(g):
            # 用默认参数捕获当前 i，避免闭包在循环结束后都引用同一个值。
            def _on_step(turn: dict, index: int = i) -> None:
                if self.on_step is not None:
                    self.on_step(index, turn)

            # 共享 maze/policy；每个 agent 有独立的 env/history/turns。
            self.agents.append(MazeAgent(
                maze,
                None,  # policy 由 AgentGroup.run() 批量调用，单 agent 不持有
                history_window=history_window,
                memory=memory,
                revisit_penalty=revisit_penalty,
                system=system,
                on_step=_on_step,
                episode_id=f"{episode_prefix}/g{i}",
            ))

    def run(self) -> list[AgentRun]:
        """跑完 G 条轨迹，返回每条轨迹的只读快照。"""
        # 只把未结束的 agent 放进本轮 batch；已结束的轨迹不再调用策略。
        active = list(self.agents)
        while active:
            # 每轮把所有活跃轨迹的上下文拼成一个 batch。
            messages_batch = [agent.messages() for agent in active]
            # 优先用批量接口；没有 act_batch 时退化为逐条 act()。
            batch_fn = getattr(self.policy, "act_batch", None)
            if batch_fn is None:
                steps = [self.policy.act(m) for m in messages_batch]
            else:
                steps = batch_fn(messages_batch)
            # 返回数量必须与 active 对齐，否则后面的 zip 会静默错位。
            if len(steps) != len(active):
                raise RuntimeError(
                    f"policy returned {len(steps)} steps for "
                    f"{len(active)} active agents")
            # 环境推进逐条执行；这里没有并发，只是共享一次策略前向。
            for agent, step in zip(active, steps):
                agent.apply(step)
            # 移除本步结束后（到达/截断/格式错误）的轨迹。
            active = [agent for agent in active if not agent.done]
        # 返回顺序与 self.agents 一致，包含提前结束的轨迹。
        return [agent.to_run() for agent in self.agents]


# 公开 API 白名单。
__all__ = ["AgentGroup"]
