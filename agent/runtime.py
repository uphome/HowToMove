"""A tool-calling maze agent with the static map in the system prompt.

The system prompt contains the complete static map:

    start, goal, walls, coordinate convention, and move-tool contract.

Each turn is a compact exchange:

    user: Begin the maze.
    assistant: <tool_call>move(...)</tool_call>
    tool: {"moved": ..., "pos": ..., "blocked": ..., "reason": ...}
    ...

`MazeAgent.apply()` executes one assistant Step. `MazeAgent.run()` is the
single-trajectory convenience loop; `AgentGroup` uses `apply()` with a
batched policy.

模块结构
    - build_agent_system：把静态地图和工具契约写进 system prompt；
    - AgentRun：一条完整轨迹的只读快照；
    - MazeAgent：单条轨迹的可变状态与消息循环；
    - AgentGroup（agent/group.py）复用 MazeAgent.apply() 做批量 rollout。

消息与状态
    base_messages: system + "Begin the maze."，整个 episode 不变；
    history:       最近的 assistant/tool 消息对，受 history_window 限制；
    env:           MazeEnv，负责位置、奖励、撞墙和终止判定；
    turns:         每一步的完整记录，训练/评测从 turn 中取 prompt 和 logprob。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from env.maze import ACTIONS, Maze, MazeEnv


def build_agent_system(maze: Maze) -> str:
    """构造静态地图的 system prompt。

    system prompt 只在 episode 开始时生成一次：完整地图 + 坐标约定 +
    move 工具的结果格式。之后每轮只追加 tool result，不再重复地图。
    """
    # 墙按 (y, x) 排序，保证同一张图每次生成的 prompt 文本完全一致，
    # 便于缓存 tokenizer 结果和复现实验；无墙时显式写 "none"。
    walls = " ".join(
        f"({x},{y})" for x, y in sorted(maze.walls, key=lambda p: (p[1], p[0]))
    ) or "none"
    return (
        f"You are an agent solving a {maze.width}x{maze.height} maze.\n"
        "Coordinates: x increases to the right, y increases downward.\n"
        f"Start: {maze.start}\n"
        f"Goal: {maze.goal}\n"
        f"Walls: {walls}\n\n"
        "You control one cell. Each turn, call the move tool with exactly one "
        "direction: up, down, left, or right.\n\n"
        "The move tool returns a compact JSON result:\n"
        "- moved: the direction you attempted\n"
        "- ok: whether the move succeeded\n"
        "- pos: your position after the move\n"
        "- blocked: whether the move was blocked\n"
        "- blocked_by: wall, boundary, or null\n"
        "- done: whether the episode ended\n"
        "- goal_delta: goal - pos\n"
        "- reason: a short explanation\n\n"
        "If you hit a wall or the map boundary, your position does not change.\n"
        "If done=true, stop calling move.\n"
        "Always call move. Never reply in plain text."
    )


@dataclass
class AgentRun:
    """一条完整轨迹的只读快照，供评测、日志和可视化使用。

    字段：
        maze:         轨迹使用的地图；
        messages:     episode 结束时的完整消息历史；
        turns:        每一步的详细记录，结构见 MazeAgent.apply；
        success:      是否正常到达终点；
        truncated:    是否因 max_steps 被截断；
        total_reward: 整条轨迹的累计奖励；
        episode_id:   外部传入的轨迹标识。
    """

    maze: Maze
    messages: list[dict]
    turns: list[dict] = field(default_factory=list)
    success: bool = False
    truncated: bool = False
    total_reward: float = 0.0
    episode_id: str | None = None

    @property
    def steps(self) -> int:
        """实际执行的 move 次数。"""
        return len(self.turns)

    def summary(self) -> dict:
        """汇总成一行指标，供批量评测和 JSON 日志使用。"""
        return {
            "level": self.maze.level,
            "seed": self.maze.seed,
            "episode_id": self.episode_id,
            "steps": self.steps,
            "success": self.success,
            "truncated": self.truncated,
            "total_reward": round(self.total_reward, 3),
            "shortest": self.maze.path_length,
            # action 为 None 表示工具调用解析失败。
            "format_errors": sum(1 for t in self.turns
                                 if t["action"] is None),
            # blocked=True 同时包含撞墙和越界。
            "collisions": sum(1 for t in self.turns
                              if t["tool_result"]["blocked"]),
        }


class MazeAgent:
    """单条迷宫轨迹的可变状态。

    维护消息历史、调用 MazeEnv 执行动作，并把每一步整理成 turn 记录。
    policy=None 时仍然可以手动 apply()，用于 SFT 回放和评测。
    """

    def __init__(
        self,
        maze: Maze,
        policy=None,
        *,
        history_window: int = 12,
        memory: int = 3,
        revisit_penalty: float = 0.0,
        system: str | None = None,
        on_step: Callable[[dict], None] | None = None,
        episode_id: str | None = None,
    ):
        """初始化一条轨迹。

        policy 为空时只能手动 apply()（SFT 回放、评测脚本）；
        history_window 控制保留最近多少组 assistant/tool 消息；
        memory / revisit_penalty 透传给 MazeEnv。
        """
        if history_window < 1:
            raise ValueError("history_window must be >= 1")
        self.maze = maze
        self.policy = policy
        # 历史窗口按“轮”计数：一轮 = assistant + tool 两条消息。
        self.history_window = history_window
        # 每步完成后的回调，便于流式记录或可视化。
        self.on_step = on_step
        self.episode_id = episode_id
        self.env = MazeEnv(maze, memory=memory,
                           revisit_penalty=revisit_penalty)
        # 实际走过的位置序列（含起点），用于可视化/分析。
        self.path: list[tuple[int, int]] = [maze.start]
        # 最近的 assistant/tool 消息对，长度上限为 2 * history_window。
        self.history: list[dict] = []
        # 每一步的完整训练/评测记录。
        self.turns: list[dict] = []
        self.total_reward = 0.0
        # system + 初始 user 消息，整个 episode 保持不变。
        self.base_messages = [
            {"role": "system",
             "content": system or build_agent_system(maze)},
            {"role": "user", "content": "Begin the maze."},
        ]

    @property
    def done(self) -> bool:
        """episode 是否已结束（到达、格式错误或截断）。"""
        return self.env.done

    def messages(self) -> list[dict]:
        """返回当前完整上下文：base_messages + 裁剪后的 history。"""
        # 拼接出新列表，调用方修改列表本身不会污染内部状态；
        # 消息 dict 仍是共享引用，不要原地修改。
        return self.base_messages + self.history

    def _trim(self) -> None:
        """把历史裁剪到最近 history_window 轮。

        history 中一轮占两条消息（assistant + tool），所以上限是
        2 * history_window；超出时成对删除最旧的一轮。
        """
        while len(self.history) > 2 * self.history_window:
            del self.history[:2]

    def _blocked_by(self, action: str | None) -> str | None:
        """在真正 step 之前判断动作会被墙还是边界挡住。

        MazeEnv.step() 只返回奖励和 reason；tool result 需要区分
        "wall" / "boundary"，所以在 agent 层先做一次预检查。
        非法动作返回 None，由 apply() 当作格式错误处理。
        """
        if action not in ACTIONS:
            return None
        dx, dy = ACTIONS[action]
        nx, ny = self.env.pos[0] + dx, self.env.pos[1] + dy
        if not (0 <= nx < self.maze.width and 0 <= ny < self.maze.height):
            return "boundary"
        if (nx, ny) in self.maze.walls:
            return "wall"
        return None

    def apply(self, step) -> dict:
        """执行一个 assistant Step，并追加一轮 assistant/tool 消息。

        `step` 通常来自 policy.act()，SFT 回放时也可以手工构造。
        流程：保存执行前 prompt → 追加 assistant 消息 → 校验动作 →
        预判撞墙/越界 → 调用 MazeEnv.step() → 追加 tool result →
        裁剪历史并生成 turn 记录。
        """
        if self.env.done:
            raise RuntimeError("agent already finished")

        # 先快照当前上下文；这将是本步训练样本的 prompt。
        prompt_messages = self.messages()
        self.history.append({"role": "assistant", "content": step.text})
        # 模型输出可能不是合法方向；统一归为 None，交给 MazeEnv 判格式错误。
        action = step.action if step.action in ACTIONS else None
        # 执行前位置，保留给调试/扩展使用。
        before = self.env.pos
        blocked_by = self._blocked_by(action)
        # 非法动作也走 step("invalid")，让环境统一产生终止结果和奖励。
        result = self.env.step(action or "invalid")
        self.path.append(result.pos)
        self.total_reward += result.reward

        # 把环境返回的 reason 转成人类可读文本，写进 tool result。
        reason = result.info.get("reason", "unknown")
        if action is None:
            reason_text = "Invalid tool call. The episode ended."
        elif blocked_by == "wall":
            reason_text = ("You hit a wall. "
                           "Your position did not change.")
        elif blocked_by == "boundary":
            reason_text = ("You hit the map boundary. "
                           "Your position did not change.")
        elif reason == "goal":
            reason_text = "You reached the goal."
        elif reason == "truncated":
            reason_text = "The step limit was reached."
        else:
            reason_text = f"You moved {action}."

        # tool result 保持紧凑 JSON，字段与 system prompt 中的契约一致。
        payload = {
            "moved": action,  # 非法动作时为 None
            "ok": action is not None and blocked_by is None,
            "pos": list(result.pos),  # 撞墙时位置不变
            "blocked": blocked_by is not None,
            "blocked_by": blocked_by,  # "wall" / "boundary" / None
            "done": bool(result.done),
            "goal_delta": [
                self.maze.goal[0] - result.pos[0],
                self.maze.goal[1] - result.pos[1],
            ],
            "reason": reason_text,
        }
        # tool 消息必须是合法 JSON 字符串，agent 下一轮直接读取它。
        self.history.append({
            "role": "tool",
            "name": "move",
            "content": json.dumps(payload, ensure_ascii=False),
        })
        # 只保留最近 history_window 轮，避免上下文无限增长。
        self._trim()

        # turn 是训练/评测的完整快照：
        #   pos/action/reward/info 用于统计；
        #   prompt/logprob/token 用于 SFT/GRPO。
        turn = {
            "turn": len(self.turns) + 1,
            "pos": list(result.pos),
            "action": action,
            "reward": round(result.reward, 4),
            "done": bool(result.done),
            "info": dict(result.info),
            "tool_result": payload,
            "assistant_text": step.text,
            "prompt": prompt_messages,
            "logprob": step.logprob,
            "prompt_ids": step.prompt_ids,
            "completion_tokens": step.tokens,
            "token_logprobs": step.token_logprobs,
        }
        self.turns.append(turn)
        # 回调在 turn 记录完成后触发，外部可以读到完整数据。
        if self.on_step is not None:
            self.on_step(turn)
        return turn

    def run(self) -> AgentRun:
        """用 policy 循环执行，直到 episode 结束。"""
        if self.policy is None:
            raise RuntimeError("MazeAgent.run requires a policy")
        while not self.env.done:
            # 每轮把完整上下文交给策略，策略返回一个 assistant Step。
            step = self.policy.act(self.messages())
            self.apply(step)
        return self.to_run()

    def to_run(self) -> AgentRun:
        """把当前状态打包成只读的 AgentRun 快照。"""
        # success 必须是“正常终止且停在终点”；单纯 truncated 不算成功。
        success = self.env.terminated and self.env.pos == self.maze.goal
        return AgentRun(
            maze=self.maze,
            messages=self.messages(),
            turns=self.turns,
            success=success,
            truncated=self.env.truncated,
            total_reward=self.total_reward,
            episode_id=self.episode_id,
        )


# 公开 API 白名单。
__all__ = ["AgentRun", "MazeAgent", "build_agent_system"]
