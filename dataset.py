"""数据集：地图记录的读写、重建、采样、单步最优动作。

设计约束（见 reports/DATASET.md）：
  - 地图以 (w, h, walls, start, goal) 的规范 JSON 哈希为唯一标识；
  - 分桶按内容哈希，保证同一张图不会跨 split；
  - 存显式坐标而不是 (level, seed)，与生成器版本解耦；
  - BFS 距离场在加载时重算（O(144)），不进文件。

模块结构：
  - 规范化与哈希：canonical_payload / content_hash / split_for_hash；
  - 记录类型：MapRecord（地图）、StateRecord（单步状态）；
  - 持久化：save_* / load_*（jsonl，一行一条记录）；
  - 数据集容器：MapDataset / StateDataset（过滤、采样、统计）；
  - 状态工具：optimal_actions / action_class / state_positions 等。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from env.maze import ACTIONS, Maze, bfs_field, generate, manhattan

# 内容哈希 → split 的桶划分：取哈希前 8 位十六进制对 100 取模，
# 得到 [0, 100) 的桶号，再按下面的区间归属。
# 用内容哈希而不是行号/文件顺序，保证数据集增删时同一张图不会换 split。
SPLIT_BUCKETS = (
    (0, 70, "train"),        # 70%
    (70, 84, "val"),         # 14%
    (84, 92, "test_id"),     # 8%
    (92, 100, "test_hard"),  # 8%
)
# 按声明顺序导出的 split 名称，供 CLI 与校验脚本遍历。
SPLITS = tuple(name for _, _, name in SPLIT_BUCKETS)


def canonical_payload(width: int, height: int, walls: Iterable, start, goal) -> str:
    """把地图压成规范 JSON 字符串，作为内容哈希的唯一输入。

    规范化保证：
      - 只含 w/h/walls/start/goal，level、seed、max_steps 不影响地图身份；
      - walls 排序后再序列化，集合/迭代顺序不同也得到同一结果；
      - 坐标统一转 int，避免 1.0 与 1 产生不同哈希；
      - sort_keys + 紧凑分隔符，跨 Python 版本输出稳定。
    """
    return json.dumps(
        {
            "w": int(width),
            "h": int(height),
            "walls": sorted([int(x), int(y)] for x, y in walls),
            "start": [int(start[0]), int(start[1])],
            "goal": [int(goal[0]), int(goal[1])],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def content_hash(width: int, height: int, walls: Iterable, start, goal) -> str:
    """地图内容的 sha256（64 位十六进制），是全局去重的唯一依据。"""
    return hashlib.sha256(
        canonical_payload(width, height, walls, start, goal).encode()
    ).hexdigest()


def split_for_hash(h: str) -> str:
    """按内容哈希前缀把地图分配到固定 split（当前比例 70/14/8/8）。"""
    # 取前 8 位十六进制（32 bit）对 100 取模，得到桶号。
    bucket = int(h[:8], 16) % 100
    for lo, hi, name in SPLIT_BUCKETS:
        # 左闭右开，边界值只会命中一个 split。
        if lo <= bucket < hi:
            return name
    # 桶定义没有覆盖 [0, 100) 时立刻暴露配置错误。
    raise AssertionError(bucket)


@dataclass(frozen=True)
class MapRecord:
    """一张地图的不可变快照，也是 jsonl 中的一行。

    字段说明：
        id:              人类可读标识，默认 "{level}-{hash[:10]}"；
        level:           生成时的难度等级（L0–L4），不参与内容哈希；
        seed:            生成种子，仅用于追溯，可为 None；
        width/height:    网格尺寸；
        max_steps:       episode 步数上限；
        walls/start/goal: 地图本体；walls 用 frozenset 便于哈希与判等；
        shortest:        BFS 最短路径长度（即 start 的距离场值）；
        detour:          shortest - manhattan(start, goal)，衡量绕墙程度；
        hash:            内容哈希，唯一性校验使用完整值。
    """

    id: str
    level: str
    seed: int | None
    width: int
    height: int
    max_steps: int
    walls: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]
    shortest: int
    detour: int
    hash: str

    # ---- 构造 ----

    @classmethod
    def from_maze(cls, maze: Maze, *, ident: str | None = None,
                  seed: int | None = None) -> "MapRecord":
        """从运行时的 Maze 构造记录（生成后立即落盘时使用）。

        ident 为空时用 "level + 哈希前 10 位" 生成稳定 id；
        seed 显式传入时覆盖 maze.seed，便于复现实验。
        """
        # 先算内容哈希，id 直接复用它的前缀，不额外引入随机数。
        h = content_hash(maze.width, maze.height, maze.walls, maze.start, maze.goal)
        return cls(
            id=ident or f"{maze.level}-{h[:10]}",
            level=maze.level,
            seed=maze.seed if seed is None else seed,
            width=maze.width,
            height=maze.height,
            max_steps=maze.max_steps,
            walls=frozenset(maze.walls),
            start=maze.start,
            goal=maze.goal,
            shortest=maze.path_length,
            detour=maze.detour,
            hash=h,
        )

    # ---- 重建 ----

    def to_maze(self) -> Maze:
        """重建可直接 rollout 的 Maze；BFS 距离场在此刻重算。"""
        # 距离场是派生数据，不落盘：重算只需 O(w*h)，还能避免文件与
        # 当前 BFS 实现版本不一致。
        dist = bfs_field(self.width, self.height, self.walls, self.goal)
        return Maze(
            width=self.width,
            height=self.height,
            walls=self.walls,
            start=self.start,
            goal=self.goal,
            max_steps=self.max_steps,
            level=self.level,
            seed=self.seed,
            dist=dist,
        )

    # ---- 序列化 ----

    def to_dict(self) -> dict:
        """转成 jsonl 友好的 dict；walls 排序保证输出稳定、可 diff。"""
        return {
            "id": self.id,
            "level": self.level,
            "seed": self.seed,
            "w": self.width,
            "h": self.height,
            "max_steps": self.max_steps,
            "walls": sorted([int(x), int(y)] for x, y in self.walls),
            "start": list(self.start),
            "goal": list(self.goal),
            "shortest": self.shortest,
            "detour": self.detour,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MapRecord":
        """从 jsonl 行恢复记录；max_steps 缺失时兼容旧数据用 30。"""
        return cls(
            id=d["id"],
            level=d["level"],
            seed=d.get("seed"),
            width=d["w"],
            height=d["h"],
            max_steps=d.get("max_steps", 30),
            walls=frozenset((int(x), int(y)) for x, y in d["walls"]),
            start=(int(d["start"][0]), int(d["start"][1])),
            goal=(int(d["goal"][0]), int(d["goal"][1])),
            shortest=d["shortest"],
            detour=d["detour"],
            hash=d["hash"],
        )


@dataclass(frozen=True)
class StateRecord:
    """地图上的一个单步状态：map_id + pos，以及 BFS 最优动作。

    该记录只描述「某一格该怎么走」，不保存完整轨迹，供单步监督/评测使用。
    字段：
        id:              状态唯一标识（默认由 map hash + pos 派生）；
        map_id:          所属地图的 MapRecord.id；
        level:           冗余保存等级，便于按 level 过滤；
        pos:             当前坐标 (x, y)；
        state:           渲染后的状态文本，作为模型输入；
        optimal_actions: 所有能把 BFS 距离减 1 的动作（可能有并列）；
        action_class:    归一化后的动作类别，用于配额采样；
        distance:        当前格到终点的 BFS 距离；
        manhattan:       当前格到终点的曼哈顿距离；
        hash:            (map_hash, pos) 的内容哈希。
    """

    id: str
    map_id: str
    level: str
    pos: tuple[int, int]
    state: str
    optimal_actions: tuple[str, ...]
    action_class: str
    distance: int
    manhattan: int
    hash: str

    def to_dict(self) -> dict:
        """转成 jsonl 友好的 dict。"""
        return {
            "id": self.id,
            "map_id": self.map_id,
            "level": self.level,
            "pos": list(self.pos),
            "state": self.state,
            "optimal_actions": list(self.optimal_actions),
            "action_class": self.action_class,
            "distance": self.distance,
            "manhattan": self.manhattan,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StateRecord":
        """从 jsonl 行恢复；旧数据缺 action_class 时按动作列表现场推导。"""
        return cls(
            id=d["id"],
            map_id=d["map_id"],
            level=d["level"],
            pos=(int(d["pos"][0]), int(d["pos"][1])),
            state=d["state"],
            optimal_actions=tuple(sorted(d["optimal_actions"])),
            action_class=d.get("action_class") or action_class(d["optimal_actions"]),
            distance=int(d["distance"]),
            manhattan=int(d["manhattan"]),
            hash=d["hash"],
        )


# ---------------------------------------------------------------- I/O


def save_records(records: Iterable[MapRecord], path: str | Path) -> int:
    """把 MapRecord 写成 jsonl（一行一条），返回写入条数。"""
    path = Path(path)
    # 自动创建父目录；目录已存在时复用。
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # newline="\n" 固定 LF，避免跨平台换行差异污染文件哈希。
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False,
                               separators=(",", ":")) + "\n")
            n += 1
    return n


def load_records(path: str | Path) -> list[MapRecord]:
    """读 jsonl，跳过空行，返回全部 MapRecord。"""
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(MapRecord.from_dict(json.loads(line)))
    return out


def save_states(states: Iterable[StateRecord], path: str | Path) -> int:
    """把 StateRecord 写成 jsonl（一行一条），返回写入条数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # 与 save_records 保持一致：UTF-8、无多余空格、固定 LF。
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in states:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False,
                               separators=(",", ":")) + "\n")
            n += 1
    return n


def load_states(path: str | Path) -> list[StateRecord]:
    """读 jsonl，跳过空行，返回全部 StateRecord。"""
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(StateRecord.from_dict(json.loads(line)))
    return out


def save_json(obj, path: str | Path) -> None:
    """写带缩进的 UTF-8 JSON（manifest、统计结果等小文件用）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def load_json(path: str | Path):
    """读 UTF-8 JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 采样


class MapDataset:
    """MapRecord 的轻量容器：支持索引、过滤和可复现采样。"""

    def __init__(self, records: list[MapRecord]):
        # 拷贝一份，避免外部列表后续修改影响数据集内容。
        self.records = list(records)

    @classmethod
    def load(cls, path: str | Path) -> "MapDataset":
        """从 jsonl 文件加载地图集。"""
        return cls(load_records(path))

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[MapRecord]:
        return iter(self.records)

    def __getitem__(self, i) -> MapRecord:
        return self.records[i]

    def filter(self, *, level: str | None = None,
               min_detour: int | None = None) -> "MapDataset":
        """按 level 与最小 detour 过滤，返回新数据集（不修改自身）。"""
        out = self.records
        # None 表示该条件不启用。
        if level is not None:
            out = [r for r in out if r.level == level]
        if min_detour is not None:
            out = [r for r in out if r.detour >= min_detour]
        return MapDataset(out)

    def sample(self, k: int, rng, *, level: str | None = None,
               levels: Iterable[str] | None = None) -> list[MapRecord]:
        """无放回抽 k 张图；level 与 levels 同时给出时取交集。"""
        # 先按条件收窄候选池，再做容量检查，报错信息更明确。
        pool = self.records
        if level is not None:
            pool = [r for r in pool if r.level == level]
        if levels is not None:
            allowed = tuple(levels)
            pool = [r for r in pool if r.level in allowed]
        if not pool:
            raise ValueError("empty pool")
        # 不做有放回兜底：k 超容量说明调用方配额算错了，直接失败。
        if k > len(pool):
            raise ValueError(f"k={k} > pool={len(pool)}")
        return rng.sample(pool, k)

    def levels(self) -> dict[str, int]:
        """返回 {level: 地图数}，按 level 名排序。"""
        counts: dict[str, int] = {}
        for r in self.records:
            counts[r.level] = counts.get(r.level, 0) + 1
        return dict(sorted(counts.items()))


class StateDataset:
    """StateRecord 的容器，接口与 MapDataset 对齐。"""

    def __init__(self, records: list[StateRecord]):
        self.records = list(records)

    @classmethod
    def load(cls, path: str | Path) -> "StateDataset":
        """从 jsonl 文件加载状态集。"""
        return cls(load_states(path))

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[StateRecord]:
        return iter(self.records)

    def __getitem__(self, i) -> StateRecord:
        return self.records[i]

    def filter(self, *, levels: Iterable[str] | None = None,
               action_classes: Iterable[str] | None = None) -> "StateDataset":
        """按 level 与动作类别过滤，返回新数据集（不修改自身）。"""
        out = self.records
        # None 表示该维度不限制；否则转成 tuple 便于成员判断。
        if levels is not None:
            allowed = tuple(levels)
            out = [r for r in out if r.level in allowed]
        if action_classes is not None:
            allowed = tuple(action_classes)
            out = [r for r in out if r.action_class in allowed]
        return StateDataset(out)

    def counts(self, key: str = "level") -> dict[str, int]:
        """按任意字段（如 level / action_class）统计分布，结果按值名排序。"""
        counts: dict[str, int] = {}
        for r in self.records:
            value = getattr(r, key)
            counts[value] = counts.get(value, 0) + 1
        return dict(sorted(counts.items()))


# ---------------------------------------------------------------- 工具


def optimal_actions(maze: Maze, pos: tuple[int, int]) -> list[str]:
    """所有能把 BFS 距离减 1 的动作（开阔区域会有并列）。"""
    d = maze.distance(pos)
    out = []
    for name, (dx, dy) in ACTIONS.items():
        nxt = (pos[0] + dx, pos[1] + dy)
        # 合法且距离严格递减，才是朝终点的最优一步。
        if maze.is_free(*nxt) and maze.distance(nxt) == d - 1:
            out.append(name)
    return out


# 单动作类别：最优动作唯一，按方向细分。
SINGLETON_CLASSES = (
    "singleton_up", "singleton_down", "singleton_left", "singleton_right",
)
# 双动作并列：只给两个直角方向的组合单独命名，其余（如对向）归 mixed_other。
MIXED_CLASSES = ("mixed_dr", "mixed_dl", "mixed_ur", "mixed_ul")
# 所有可能类别，供配额采样与统计遍历。
ACTION_CLASSES = SINGLETON_CLASSES + MIXED_CLASSES + ("mixed_other", "other", "none")

# 双动作集合 → 类别名；frozenset 保证与动作顺序无关。
_PAIR_CLASS = {
    frozenset(("down", "right")): "mixed_dr",
    frozenset(("down", "left")): "mixed_dl",
    frozenset(("up", "right")): "mixed_ur",
    frozenset(("up", "left")): "mixed_ul",
}


def action_class(actions: Iterable[str]) -> str:
    """把 optimal_actions 归一成可配额的类别。"""
    acts = frozenset(actions)
    if not acts:
        # 无最优动作：不可达、已在终点等边界情况。
        return "none"
    if len(acts) == 1:
        return "singleton_" + next(iter(acts))
    if len(acts) == 2:
        return _PAIR_CLASS.get(acts, "mixed_other")
    # 3 个及以上并列，通常出现在开阔区域。
    return "other"


def state_hash(map_hash: str, pos: tuple[int, int]) -> str:
    """状态标识：地图内容哈希 + 坐标，保证同图同格稳定复现。"""
    return hashlib.sha256(
        f"{map_hash}:{int(pos[0])},{int(pos[1])}".encode()
    ).hexdigest()


def state_positions(maze: Maze, k: int, rng, *, min_dist: int = 3) -> list[tuple[int, int]]:
    """取 k 个「距终点 >= min_dist」的自由格（含起点）。"""
    # 候选包含起点：绕行地图里起点本身距离就很远，天然满足条件。
    cand = [(x, y) for y in range(maze.height) for x in range(maze.width)
            if maze.is_free(x, y) and maze.distance((x, y)) >= min_dist]
    if not cand:
        # 兜底：极端地图没有任何满足距离的自由格时退回起点。
        return [maze.start]
    if len(cand) <= k:
        # 候选不足时全部返回，不重复采样。
        return cand
    return rng.sample(cand, k)


def build_eval_states(records: list[MapRecord], k: int, seed: int = 0) -> list[dict]:
    """固定一批单步评测状态（不参与训练）。"""
    # 延迟导入：只有评测路径需要 render，避免加载 dataset 时引入渲染依赖。
    import random

    from env.render import render_state

    rng = random.Random(seed)
    picks = records[: k]  # 固定取前 k 张，评测集与训练脚本解耦
    out = []
    for i, rec in enumerate(picks):
        maze = rec.to_maze()
        # 每张图采 1 个状态；min_dist=3 避开终点附近过于简单的格子。
        pos = state_positions(maze, 1, rng, min_dist=3)[0]
        out.append({
            "id": f"es-{i:04d}",
            "map_id": rec.id,
            "level": rec.level,
            "pos": list(pos),
            "state": render_state(maze, pos),
            "optimal_actions": optimal_actions(maze, pos),
            "distance": maze.distance(pos),
            "manhattan": manhattan(pos, maze.goal),
        })
    return out


# 公开 API 白名单：from dataset import * 只会带出这些名字。
__all__ = [
    "SPLITS", "MapRecord", "MapDataset", "StateRecord", "StateDataset",
    "ACTION_CLASSES", "MIXED_CLASSES", "SINGLETON_CLASSES",
    "action_class", "build_eval_states", "canonical_payload", "content_hash",
    "load_json", "load_records", "load_states", "optimal_actions",
    "save_json", "save_records", "save_states", "split_for_hash",
    "state_hash", "state_positions",
]
