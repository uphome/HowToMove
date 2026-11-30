"""12x12 网格迷宫环境。

坐标约定
    grid[y][x]，y 向下增长。
    up = y-1, down = y+1, left = x-1, right = x+1。

设计要点
    - 墙只负责"形状"，可解性与难度由 BFS 距离场裁决；
    - 距离场是从终点反向 BFS 得到的全图最短距离，供 step() 做
      potential-based 距离塑形（绕墙时不会先吃负奖励）；
    - 生成阶段就保证 dist[start] <= max_steps - 2，否则 +50 永远拿不到。

模块结构
    - 基础工具：manhattan / bfs_field；
    - 墙形生成：_vertical_wall / _horizontal_wall / _l_wall / _u_wall，
      由 _make_walls 按 level 组装；
    - 地图生成：_place 选 start/goal，generate 负责重试与打包；
    - 运行时：Maze 只读查询，MazeEnv 维护单条轨迹的可变状态。

奖励设计
    - 每步固定 -0.1，撞墙/越界 -2，非法动作 -10；
    - 距离塑形按 BFS 距离变化给 ±1，而不是按曼哈顿距离；
    - 到达终点 +50，重复踩已访问格 -0.5（抑制绕圈）。
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

# 网格字符：仅用于 ASCII 渲染，不参与逻辑判断。
WALL = "#"
FREE = "."
AGENT = "A"
GOAL = "G"

# 动作名 → (dx, dy)；坐标约定 x 向右、y 向下。
ACTIONS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

# 奖励项；step() 中按事件累加。
REWARD_FORMAT = -10.0      # 动作不是合法方向（格式错误），直接终止
REWARD_COLLISION = -2.0    # 撞墙或越界，位置不变
REWARD_TERMINAL = 50.0     # 到达终点
REWARD_STEP = -0.1         # 每步时间惩罚，鼓励更短路径
REWARD_DISTANCE = 1.0      # 距离塑形系数：BFS 距离每减少 1 得 +1
# 重复访问已经走过的格子；最优路径是简单路径，不应出现循环。
REWARD_REVISIT = -0.5

INF = 10**9  # BFS 中表示不可达
LEVELS = ("L0", "L1", "L2", "L3", "L4")

# 各等级的生成约束：
#   min_dist   = start 到 goal 的最短距离下限（同时受 max_steps-2 限制）；
#   min_detour = 最短路相对曼哈顿距离的最小绕行量。
#
# detour = shortest_path - manhattan，在 4 邻域网格上恒为偶数
# （每多走一步"远离"就多 2）。所以 2 = 至少倒退 1 步，4 = 至少倒退 2 步。
LEVEL_RULES: dict[str, dict[str, int]] = {
    "L0": {"min_dist": 8, "min_detour": 0},
    "L1": {"min_dist": 8, "min_detour": 2},
    "L2": {"min_dist": 8, "min_detour": 2},
    "L3": {"min_dist": 8, "min_detour": 4},
    "L4": {"min_dist": 8, "min_detour": 2},
}


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    """两点的 4 邻域曼哈顿距离。"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_field(
    width: int,
    height: int,
    walls: frozenset[tuple[int, int]] | set[tuple[int, int]],
    goal: tuple[int, int],
) -> list[list[int]]:
    """从 goal 出发的 4 邻域 BFS 距离场，不可达为 INF。"""
    dist = [[INF] * width for _ in range(height)]
    gx, gy = goal
    # 非法 goal（越界或在墙里）时整张图都不可达。
    if not (0 <= gx < width and 0 <= gy < height) or (gx, gy) in walls:
        return dist
    dist[gy][gx] = 0
    queue = deque([(gx, gy)])
    while queue:
        x, y = queue.popleft()
        nd = dist[y][x] + 1
        for dx, dy in ACTIONS.values():
            nx, ny = x + dx, y + dy
            # 只扩展界内、非墙、尚未访问的格子；首次访问即最短。
            if (
                0 <= nx < width
                and 0 <= ny < height
                and (nx, ny) not in walls
                and dist[ny][nx] == INF
            ):
                dist[ny][nx] = nd
                queue.append((nx, ny))
    return dist


# ---------------------------------------------------------------- 形状生成


def _vertical_wall(width: int, height: int, rng: random.Random) -> set[tuple[int, int]]:
    """竖墙 + 1 格门。

    x 固定在 [2, width-3]，y 取一段长度至少 3 的区间，门洞随机留在段内；
    这样墙至少有 2 格实体 + 1 格门，不会退化成单格。
    """
    x = rng.randint(2, width - 3)
    y0 = rng.randint(0, height - 3)
    y1 = rng.randint(y0 + 2, height - 1)
    door = rng.randint(y0, y1)
    return {(x, y) for y in range(y0, y1 + 1) if y != door}


def _horizontal_wall(width: int, height: int, rng: random.Random) -> set[tuple[int, int]]:
    """横墙 + 1 格门。

    与竖墙对称：y 固定在 [2, height-3]，x 取一段长度至少 3 的区间。
    """
    y = rng.randint(2, height - 3)
    x0 = rng.randint(0, width - 3)
    x1 = rng.randint(x0 + 2, width - 1)
    door = rng.randint(x0, x1)
    return {(x, y) for x in range(x0, x1 + 1) if x != door}


def _l_wall(width: int, height: int, rng: random.Random) -> set[tuple[int, int]]:
    """L 型墙：一横一竖，四向随机。"""
    arm_x = rng.randint(2, 4)
    arm_y = rng.randint(2, 4)
    cx = rng.randint(1, width - 2)
    cy = rng.randint(1, height - 2)
    sx = rng.choice((-1, 1))
    sy = rng.choice((-1, 1))
    # 从拐角 (cx, cy) 向 x/y 方向各伸出一段，两臂共享拐角。
    cells = {(cx + sx * i, cy) for i in range(arm_x + 1)}
    cells |= {(cx, cy + sy * j) for j in range(arm_y + 1)}
    # 越界保护：把伸出地图的格子裁掉，允许 L 型贴边。
    return {
        (x, y) for (x, y) in cells if 0 <= x < width and 0 <= y < height
    }


def _rotate_cells(
    cells: set[tuple[int, int]], w: int, h: int, k: int
) -> tuple[set[tuple[int, int]], int, int]:
    """在 w x h 的局部包围盒内旋转 k*90 度，返回新格子与新宽高。"""
    # 奇数次旋转会交换宽高。
    if k % 2 == 0:
        nw, nh = w, h
    else:
        nw, nh = h, w
    out: set[tuple[int, int]] = set()
    for i, j in cells:
        # i 沿宽度、j 沿高度；下面是四种旋转的坐标映射。
        if k % 4 == 0:
            ni, nj = i, j
        elif k % 4 == 1:
            ni, nj = h - 1 - j, i
        elif k % 4 == 2:
            ni, nj = w - 1 - i, h - 1 - j
        else:
            ni, nj = j, w - 1 - i
        out.add((ni, nj))
    return out, nw, nh


def _u_wall(width: int, height: int, rng: random.Random) -> set[tuple[int, int]]:
    """U/C 型墙：三面围死 + 一面留 1~2 格窄门。

    这是真正会逼模型"先远离目标"的形状，也是 BFS 距离奖励相对 Manhattan
    的唯一价值所在。
    """
    # 先在局部坐标系里搭一个开口朝上的 U：
    # 底边 + 左右两边是墙，顶边留 door_w 格门。
    w = rng.randint(3, 5)
    h = rng.randint(3, 4)
    local: set[tuple[int, int]] = set()
    for i in range(w):
        local.add((i, h - 1))
    for j in range(h):
        local.add((0, j))
        local.add((w - 1, j))
    door_w = rng.randint(1, 2)
    door_start = rng.randint(0, w - door_w)
    for i in range(w):
        if not (door_start <= i < door_start + door_w):
            local.add((i, 0))

    # 随机旋转 0/90/180/270 度，再平移到地图内；平移后可能贴边但不越界。
    local, w, h = _rotate_cells(local, w, h, rng.randint(0, 3))
    x0 = rng.randint(0, width - w)
    y0 = rng.randint(0, height - h)
    return {(x0 + i, y0 + j) for (i, j) in local}


_SHAPES = {
    # L1 是单面墙：方向必须随机覆盖竖墙和横墙，否则左右和上下
    # 被墙阻挡的样本会系统性缺失。
    "L1": (_vertical_wall, _horizontal_wall),
    # L2 只有 L 型；L3 只有 U 型；L4 从三种形状里随机叠加。
    "L2": (_l_wall,),
    "L3": (_u_wall,),
    "L4": (_vertical_wall, _l_wall, _u_wall),
}


def _make_walls(
    level: str, width: int, height: int, rng: random.Random
) -> set[tuple[int, int]]:
    """按 level 生成墙体集合；L0 直接返回空集。"""
    if level == "L0":
        return set()
    pool = _SHAPES[level]
    # 除 L4 外每张图只放一个形状；L4 随机叠加 1~3 个。
    n = 1 if level != "L4" else rng.randint(1, 3)
    walls: set[tuple[int, int]] = set()
    for _ in range(n):
        # 多个形状可能重叠，直接取并集即可；重叠不会破坏后续 BFS 过滤。
        walls |= rng.choice(pool)(width, height, rng)
    return walls


def _place(
    walls: set[tuple[int, int]],
    width: int,
    height: int,
    max_steps: int,
    min_dist: int,
    min_detour: int,
    rng: random.Random,
):
    """在自由格中挑一对 (start, goal)，满足距离与绕行约束。

    一次性扫完所有候选，不靠盲重试：先随机 goal，算出全图距离场，
    再筛出同时满足 min_dist / max_steps-2 / min_detour 的 start 候选。
    """
    # 枚举所有非墙格；12x12 下最多 144 个，扫描成本可忽略。
    free = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if (x, y) not in walls
    ]
    if len(free) < 2:
        return None
    # 先定 goal，整张图的 BFS 距离场才有意义。
    goal = rng.choice(free)
    dist = bfs_field(width, height, walls, goal)
    # 候选需同时满足：
    #   1) min_dist <= 距离 <= max_steps - 2（难度 + 执行余量）；
    #   2) 距离 - 曼哈顿距离 >= min_detour（确实需要绕墙）。
    cands = [
        (x, y)
        for (x, y) in free
        if min_dist <= dist[y][x] <= max_steps - 2
        and dist[y][x] - manhattan((x, y), goal) >= min_detour
    ]
    if not cands:
        return None
    # start 在合格候选中均匀随机。
    start = rng.choice(cands)
    return start, goal, dist


# ---------------------------------------------------------------- Maze


@dataclass(frozen=True)
class Maze:
    """一张不可变地图 + 预计算的 BFS 距离场。

    `dist` 是派生数据：从 goal 反向 BFS 得到，加载时由
    MapRecord.to_maze() 重算；`compare=False` 避免它参与判等。
    """

    width: int
    height: int
    walls: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]
    max_steps: int
    level: str = "L0"
    seed: int | None = None
    # 不可达为 INF；不参与 repr 和相等性比较。
    dist: list[list[int]] = field(default_factory=list, repr=False, compare=False)

    def distance(self, pos: tuple[int, int]) -> int:
        """查 BFS 距离场；不可达返回 INF。"""
        return self.dist[pos[1]][pos[0]]

    @property
    def path_length(self) -> int:
        """最短路径长度（起点到终点的 BFS 距离）。"""
        return self.distance(self.start)

    @property
    def detour(self) -> int:
        """最短路相对曼哈顿距离的绕行量；4 邻域下恒为偶数。"""
        return self.path_length - manhattan(self.start, self.goal)

    def is_free(self, x: int, y: int) -> bool:
        """界内且不是墙。"""
        return 0 <= x < self.width and 0 <= y < self.height and (x, y) not in self.walls

    def shortest_path(self) -> list[tuple[int, int]]:
        """沿距离场下降的一条最短路（含起点与终点）。"""
        path = [self.start]
        pos = self.start
        d = self.distance(pos)
        while pos != self.goal:
            for dx, dy in ACTIONS.values():
                nxt = (pos[0] + dx, pos[1] + dy)
                if self.is_free(*nxt) and self.distance(nxt) == d - 1:
                    # 找到任意一个距离递减的邻居就前进；这里不追求随机性，
                    # 需要随机最短路请用 agent.sft_data.random_shortest_path。
                    pos = nxt
                    d -= 1
                    path.append(pos)
                    break
            else:  # pragma: no cover - BFS 距离场保证不会发生
                raise RuntimeError(f"no descending neighbour from {pos}")
        return path

    def to_ascii(self, pos: tuple[int, int] | None = None) -> str:
        """渲染 ASCII 地图；pos 默认取起点。

        字符优先级：agent > goal > wall > free，因此 agent 走到 goal
        时显示 A 而不是 G。
        """
        pos = self.start if pos is None else pos
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                if (x, y) == pos:
                    row.append(AGENT)
                elif (x, y) == self.goal:
                    row.append(GOAL)
                elif (x, y) in self.walls:
                    row.append(WALL)
                else:
                    row.append(FREE)
            rows.append("".join(row))
        return "\n".join(rows)


def generate(
    level: str = "L0",
    *,
    width: int = 12,
    height: int = 12,
    max_steps: int = 30,
    seed: int | None = None,
    max_attempts: int = 200,
) -> Maze:
    """生成一张满足全部不变量的迷宫。

    反复尝试"随机墙形 + 随机 start/goal"，直到 _place 找到满足
    min_dist / min_detour / max_steps 的组合；max_attempts 次仍失败则报错。
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}, expected one of {LEVELS}")
    if max_steps < 4:
        raise ValueError("max_steps too small")
    # 每个 level 的距离/绕行约束。
    rules = LEVEL_RULES[level]
    # 固定 seed 时整个重试序列可复现。
    rng = random.Random(seed)

    for _ in range(max_attempts):
        walls = _make_walls(level, width, height, rng)
        placed = _place(
            walls,
            width,
            height,
            max_steps,
            rules["min_dist"],
            rules["min_detour"],
            rng,
        )
        if placed is None:
            # 当前墙形不可用（太封闭/找不到满足距离的 start），换一张。
            continue
        start, goal, dist = placed
        return Maze(
            width=width,
            height=height,
            walls=frozenset(walls),
            start=start,
            goal=goal,
            max_steps=max_steps,
            level=level,
            seed=seed,
            dist=dist,
        )

    # 200 次都失败通常是参数不合理（如 max_steps 太小）。
    raise RuntimeError(f"failed to generate maze: level={level} seed={seed}")


# ---------------------------------------------------------------- Episode


@dataclass
class StepResult:
    """一次 step 的返回值：新位置、奖励、是否结束、调试信息。"""

    pos: tuple[int, int]
    reward: float
    done: bool
    info: dict


class MazeEnv:
    """单条轨迹的可变状态：位置 / 步数 / 最近动作 / 是否结束。"""

    def __init__(self, maze: Maze, memory: int = 3,
                 revisit_penalty: float = REWARD_REVISIT):
        self.maze = maze
        self.memory = memory
        self.revisit_penalty = revisit_penalty
        # ---- 单条轨迹的可变状态 ----
        self.pos = maze.start
        self.steps = 0
        # 最近 memory 个动作，供观测/调试使用。
        self.last_actions: list[str] = []
        # 已访问格集合，用于重复访问惩罚。
        self.visited: set[tuple[int, int]] = {maze.start}
        self.done = False
        # terminated=正常终止（到达/格式错误），truncated=步数耗尽。
        self.terminated = False
        self.truncated = False

    def reset(self) -> tuple[int, int]:
        """回到起点并清空轨迹状态。"""
        self.pos = self.maze.start
        self.steps = 0
        self.last_actions = []
        self.visited = {self.maze.start}
        self.done = False
        self.terminated = False
        self.truncated = False
        return self.pos

    def step(self, action: str) -> StepResult:
        """执行一个动作。

        奖励顺序：步数惩罚 → 格式错误 / 撞墙 → 重复访问与距离变化
        → 到达奖励；步数耗尽时标记 truncated。
        """
        if self.done:
            raise RuntimeError("episode already finished")
        maze = self.maze
        self.steps += 1
        # 先记时间惩罚，后续事件在此基础上累加。
        reward = REWARD_STEP

        if action not in ACTIONS:
            # 非法动作直接终止 episode；在工具调用协议里属于格式错误。
            reward += REWARD_FORMAT
            self._record("bad")
            return self._finish(reward, reason="bad_format")

        self._record(action)
        x, y = self.pos
        dx, dy = ACTIONS[action]
        nx, ny = x + dx, y + dy

        if not maze.is_free(nx, ny):
            # 撞墙/越界：位置不变，但消耗一步。
            reward += REWARD_COLLISION
            return self._after_step(reward, reason="collision")

        # 潜力塑形：BFS 距离每减少 1 得 +1，增加 1 得 -1。
        delta = maze.dist[y][x] - maze.dist[ny][nx]
        self.pos = (nx, ny)
        revisit = self.pos in self.visited
        if revisit:
            # 重复访问惩罚只在踩进已访问格时给一次。
            reward += self.revisit_penalty
        self.visited.add(self.pos)
        reward += REWARD_DISTANCE * delta

        if self.pos == maze.goal:
            # 到达终点优先于步数截断：先返回 goal 结果。
            reward += REWARD_TERMINAL
            return self._finish(reward, reason="goal")

        return self._after_step(reward, reason="move", delta=delta,
                                revisit=revisit)

    def _record(self, action: str) -> None:
        """维护最近动作的滑动窗口。"""
        if self.memory <= 0:
            return
        self.last_actions.append(action)
        # 只保留最后 memory 个动作。
        if len(self.last_actions) > self.memory:
            del self.last_actions[: -self.memory]

    def _finish(self, reward: float, reason: str, **extra) -> StepResult:
        """正常终止（到达终点/格式错误），不会走到截断逻辑。"""
        self.done = True
        self.terminated = True
        return StepResult(
            self.pos, reward, True, {"reason": reason, "steps": self.steps, **extra}
        )

    def _after_step(self, reward: float, reason: str, **extra) -> StepResult:
        """非终止动作的收尾：检查步数预算，决定继续还是截断。"""
        if self.steps >= self.maze.max_steps:
            # 用完 max_steps 仍未结束：标记 truncated，交给上层区分 timeout。
            self.done = True
            self.truncated = True
            return StepResult(
                self.pos,
                reward,
                True,
                {
                    "reason": "truncated",
                    "last_reason": reason,
                    "steps": self.steps,
                    **extra,
                },
            )
        return StepResult(
            self.pos, reward, False, {"reason": reason, "steps": self.steps, **extra}
        )
