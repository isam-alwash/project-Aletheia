from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

SOLVED_FACELETS = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"
FACE_ORDER = ("U", "R", "F", "D", "L", "B")

# Cubie indices
# Corners: URF(0), UFL(1), ULB(2), UBR(3), DFR(4), DLF(5), DBL(6), DRB(7)
# Edges:   UR(0), UF(1), UL(2), UB(3), DR(4), DF(5), DL(6), DB(7), FR(8), FL(9), BL(10), BR(11)

CORNER_FACELETS = (
    (8, 9, 20),   # URF: U8, R0, F2
    (6, 18, 38),  # UFL: U6, F0, L2
    (0, 36, 47),  # ULB: U0, L0, B2
    (2, 45, 11),  # UBR: U2, B0, R2
    (29, 26, 15), # DFR: D2, F8, R6
    (27, 44, 24), # DLF: D0, L8, F6
    (33, 53, 42), # DBL: D6, B8, L6
    (35, 17, 51), # DRB: D8, R8, B6
)

EDGE_FACELETS = (
    (5, 10),  # UR
    (7, 19),  # UF
    (3, 37),  # UL
    (1, 46),  # UB
    (32, 16), # DR
    (28, 25), # DF
    (30, 43), # DL
    (34, 52), # DB
    (23, 12), # FR
    (21, 41), # FL
    (50, 39), # BL
    (48, 14), # BR
)

CORNER_COLORS = (
    ("U", "R", "F"),
    ("U", "F", "L"),
    ("U", "L", "B"),
    ("U", "B", "R"),
    ("D", "F", "R"),
    ("D", "L", "F"),
    ("D", "B", "L"),
    ("D", "R", "B"),
)

EDGE_COLORS = (
    ("U", "R"),
    ("U", "F"),
    ("U", "L"),
    ("U", "B"),
    ("D", "R"),
    ("D", "F"),
    ("D", "L"),
    ("D", "B"),
    ("F", "R"),
    ("F", "L"),
    ("B", "L"),
    ("B", "R"),
)

# Quarter-turn clockwise cubie permutations for U, R, F, D, L, B
_BASE_CP = (
    (3, 0, 1, 2, 4, 5, 6, 7),  # U
    (4, 1, 2, 0, 7, 5, 6, 3),  # R
    (1, 5, 2, 3, 0, 4, 6, 7),  # F
    (0, 1, 2, 3, 5, 6, 7, 4),  # D
    (0, 2, 6, 3, 4, 1, 5, 7),  # L
    (0, 1, 3, 7, 4, 5, 2, 6),  # B
)
_BASE_CO = (
    (0, 0, 0, 0, 0, 0, 0, 0),  # U
    (2, 0, 0, 1, 1, 0, 0, 2),  # R
    (1, 2, 0, 0, 2, 1, 0, 0),  # F
    (0, 0, 0, 0, 0, 0, 0, 0),  # D
    (0, 1, 2, 0, 0, 2, 1, 0),  # L
    (0, 0, 1, 2, 0, 0, 2, 1),  # B
)
_BASE_EP = (
    (3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11),   # U
    (8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0),   # R
    (0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11),   # F
    (0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11),   # D
    (0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11),   # L
    (0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7),   # B
)
_BASE_EO = (
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # U
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # R
    (0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0),  # F
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # D
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # L
    (0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1),  # B
)

ALL_MOVES = (
    "U", "U2", "U'",
    "R", "R2", "R'",
    "F", "F2", "F'",
    "D", "D2", "D'",
    "L", "L2", "L'",
    "B", "B2", "B'",
)
PHASE2_MOVE_IDS = (0, 1, 2, 4, 7, 9, 10, 11, 13, 16)  # U, U2, U', R2, F2, D, D2, D', L2, B2


@dataclass
class CubieCube:
    cp: list[int]
    co: list[int]
    ep: list[int]
    eo: list[int]

    @classmethod
    def solved(cls) -> "CubieCube":
        return cls(list(range(8)), [0] * 8, list(range(12)), [0] * 12)

    def copy(self) -> "CubieCube":
        return CubieCube(self.cp[:], self.co[:], self.ep[:], self.eo[:])

    def multiply(self, move: "CubieCube") -> "CubieCube":
        ncp = [self.cp[move.cp[i]] for i in range(8)]
        nco = [(self.co[move.cp[i]] + move.co[i]) % 3 for i in range(8)]
        nep = [self.ep[move.ep[i]] for i in range(12)]
        neo = [(self.eo[move.ep[i]] + move.eo[i]) % 2 for i in range(12)]
        return CubieCube(ncp, nco, nep, neo)

    def to_facelets(self) -> str:
        out = ["?"] * 54
        for idx, face in enumerate(FACE_ORDER):
            out[idx * 9 + 4] = face
        for pos in range(8):
            c = self.cp[pos]
            ori = self.co[pos]
            for k in range(3):
                out[CORNER_FACELETS[pos][(k + ori) % 3]] = CORNER_COLORS[c][k]
        for pos in range(12):
            e = self.ep[pos]
            ori = self.eo[pos]
            for k in range(2):
                out[EDGE_FACELETS[pos][(k + ori) % 2]] = EDGE_COLORS[e][k]
        return "".join(out)

    @classmethod
    def from_facelets(cls, facelets: str) -> "CubieCube":
        s = facelets.strip().upper()
        if len(s) != 54:
            raise ValueError("Cube string must have exactly 54 stickers")
        for f in FACE_ORDER:
            if s.count(f) != 9:
                raise ValueError(f"Face '{f}' must appear exactly 9 times (got {s.count(f)})")
        for idx, f in enumerate(FACE_ORDER):
            if s[idx * 9 + 4] != f:
                raise ValueError(f"Center sticker of face {f} must be '{f}'")

        cp = [-1] * 8
        co = [0] * 8
        for pos, flets in enumerate(CORNER_FACELETS):
            cols = tuple(s[i] for i in flets)
            ori = -1
            for k, c in enumerate(cols):
                if c in ("U", "D"):
                    ori = k
                    break
            if ori == -1:
                raise ValueError(f"Invalid corner colors at position {pos}: {cols}")
            c1 = cols[(ori + 1) % 3]
            c2 = cols[(ori + 2) % 3]
            matched = -1
            for cid, target in enumerate(CORNER_COLORS):
                if cols[ori] == target[0] and c1 == target[1] and c2 == target[2]:
                    matched = cid
                    break
            if matched == -1:
                raise ValueError(f"Impossible corner sticker orientation at position {pos}: {cols}")
            cp[pos] = matched
            co[pos] = ori

        ep = [-1] * 12
        eo = [0] * 12
        for pos, flets in enumerate(EDGE_FACELETS):
            cols = (s[flets[0]], s[flets[1]])
            matched = -1
            ori = 0
            for eid, target in enumerate(EDGE_COLORS):
                if cols == target:
                    matched = eid
                    ori = 0
                    break
                if (cols[1], cols[0]) == target:
                    matched = eid
                    ori = 1
                    break
            if matched == -1:
                raise ValueError(f"Invalid edge sticker pair at position {pos}: {cols}")
            ep[pos] = matched
            eo[pos] = ori

        if sorted(cp) != list(range(8)):
            raise ValueError("Duplicate or missing corner cubie")
        if sorted(ep) != list(range(12)):
            raise ValueError("Duplicate or missing edge cubie")
        if sum(co) % 3 != 0:
            raise ValueError("Corner twist parity invalid (check scanned colors)")
        if sum(eo) % 2 != 0:
            raise ValueError("Edge flip parity invalid (check scanned colors)")
        if _perm_parity(cp) != _perm_parity(ep):
            raise ValueError("Permutation parity invalid (two pieces appear swapped)")

        return cls(cp, co, ep, eo)

    # --- Coordinate encoders / decoders ---
    def get_twist(self) -> int:
        val = 0
        for i in range(7):
            val = 3 * val + self.co[i]
        return val

    def set_twist(self, twist: int) -> None:
        total = 0
        for i in range(6, -1, -1):
            self.co[i] = twist % 3
            total += self.co[i]
            twist //= 3
        self.co[7] = (3 - (total % 3)) % 3

    def get_flip(self) -> int:
        val = 0
        for i in range(11):
            val = 2 * val + self.eo[i]
        return val

    def set_flip(self, flip: int) -> None:
        total = 0
        for i in range(10, -1, -1):
            self.eo[i] = flip % 2
            total += self.eo[i]
            flip //= 2
        self.eo[11] = total % 2

    def get_udslice(self) -> int:
        # Rank of 4 E-slice edges {8,9,10,11} among 12 edge positions (0..494, 0 = solved)
        occupied = [self.ep[i] >= 8 for i in range(12)]
        return _comb_rank(occupied, 4)

    def set_udslice(self, idx: int) -> None:
        occupied = _comb_unrank(idx, 12, 4)
        e_slice = [8, 9, 10, 11]
        other = [0, 1, 2, 3, 4, 5, 6, 7]
        ei, oi = 0, 0
        for i in range(12):
            if occupied[i]:
                self.ep[i] = e_slice[ei]
                ei += 1
            else:
                self.ep[i] = other[oi]
                oi += 1

    def get_cp(self) -> int:
        return _perm_rank(self.cp)

    def set_cp(self, idx: int) -> None:
        self.cp = _perm_unrank(idx, 8)

    def get_ud_ep(self) -> int:
        return _perm_rank(self.ep[:8])

    def set_ud_ep(self, idx: int) -> None:
        self.ep[:8] = _perm_unrank(idx, 8)

    def get_eslice_perm(self) -> int:
        return _perm_rank([e - 8 for e in self.ep[8:]])

    def set_eslice_perm(self, idx: int) -> None:
        self.ep[8:] = [8 + v for v in _perm_unrank(idx, 4)]


def _perm_parity(arr: list[int]) -> int:
    inv = 0
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] > arr[j]:
                inv ^= 1
    return inv


def _comb_rank(bits: list[bool], k: int) -> int:
    rank = 0
    rem = k
    n = len(bits)
    for i in range(n - 1, -1, -1):
        if bits[i]:
            rank += math.comb(i, rem)
            rem -= 1
    # Offset so solved E-slice (indices 8..11 -> bits[8..11]=True) maps to 0
    solved_rank = math.comb(11, 4) + math.comb(10, 3) + math.comb(9, 2) + math.comb(8, 1)
    return (solved_rank - rank) if rank <= solved_rank else rank


def _comb_unrank(idx: int, n: int, k: int) -> list[bool]:
    solved_rank = math.comb(11, 4) + math.comb(10, 3) + math.comb(9, 2) + math.comb(8, 1)
    rank = solved_rank - idx
    bits = [False] * n
    rem = k
    for i in range(n - 1, -1, -1):
        if rem == 0:
            break
        c = math.comb(i, rem)
        if rank >= c:
            bits[i] = True
            rank -= c
            rem -= 1
    return bits


def _perm_rank(perm: list[int]) -> int:
    n = len(perm)
    rank = 0
    for i in range(n):
        smaller = 0
        for j in range(i + 1, n):
            if perm[j] < perm[i]:
                smaller += 1
        rank += smaller * math.factorial(n - 1 - i)
    return rank


def _perm_unrank(rank: int, n: int) -> list[int]:
    avail = list(range(n))
    out: list[int] = []
    rem = rank
    for i in range(n - 1, -1, -1):
        f = math.factorial(i)
        q, rem = divmod(rem, f)
        out.append(avail.pop(q))
    return out


def _build_move_cubes() -> list[CubieCube]:
    base = [
        CubieCube(list(_BASE_CP[i]), list(_BASE_CO[i]), list(_BASE_EP[i]), list(_BASE_EO[i]))
        for i in range(6)
    ]
    moves: list[CubieCube] = []
    for f in range(6):
        c1 = base[f]
        c2 = c1.multiply(base[f])
        c3 = c2.multiply(base[f])
        moves.extend((c1, c2, c3))
    return moves


MOVE_CUBES = _build_move_cubes()


def apply_moves_to_facelets(facelets: str, moves: list[str]) -> str:
    cube = CubieCube.from_facelets(facelets)
    for mv in moves:
        idx = ALL_MOVES.index(mv)
        cube = cube.multiply(MOVE_CUBES[idx])
    return cube.to_facelets()


def parse_move_sequence(seq: str) -> list[str]:
    tokens = seq.strip().split()
    out: list[str] = []
    for tok in tokens:
        norm = tok[0].upper() + tok[1:]
        if norm not in ALL_MOVES:
            raise ValueError(f"Unknown Rubik's move: {tok}")
        out.append(norm)
    return out


class KociembaSolver:
    """
    Pure-Python + NumPy Kociemba Two-Phase 3x3x3 Rubik's Cube Solver.
    Tables are built lazily in ~0.5s using vectorized NumPy BFS and cached in memory.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False

    def _ensure_tables(self) -> None:
        with self._lock:
            if self._ready:
                return

            self.twist_move = np.zeros((2187, 18), dtype=np.int16)
            c = CubieCube.solved()
            for i in range(2187):
                c.set_twist(i)
                for m in range(18):
                    self.twist_move[i, m] = c.multiply(MOVE_CUBES[m]).get_twist()

            self.flip_move = np.zeros((2048, 18), dtype=np.int16)
            c = CubieCube.solved()
            for i in range(2048):
                c.set_flip(i)
                for m in range(18):
                    self.flip_move[i, m] = c.multiply(MOVE_CUBES[m]).get_flip()

            self.udslice_move = np.zeros((495, 18), dtype=np.int16)
            c = CubieCube.solved()
            for i in range(495):
                c.set_udslice(i)
                for m in range(18):
                    self.udslice_move[i, m] = c.multiply(MOVE_CUBES[m]).get_udslice()

            self.cp_move = np.zeros((40320, 10), dtype=np.int32)
            c = CubieCube.solved()
            for i in range(40320):
                c.set_cp(i)
                for k, m in enumerate(PHASE2_MOVE_IDS):
                    self.cp_move[i, k] = c.multiply(MOVE_CUBES[m]).get_cp()

            self.ep_move = np.zeros((40320, 10), dtype=np.int32)
            c = CubieCube.solved()
            for i in range(40320):
                c.set_ud_ep(i)
                for k, m in enumerate(PHASE2_MOVE_IDS):
                    self.ep_move[i, k] = c.multiply(MOVE_CUBES[m]).get_ud_ep()

            self.eslice_move = np.zeros((24, 10), dtype=np.int8)
            c = CubieCube.solved()
            for i in range(24):
                c.set_eslice_perm(i)
                for k, m in enumerate(PHASE2_MOVE_IDS):
                    self.eslice_move[i, k] = c.multiply(MOVE_CUBES[m]).get_eslice_perm()

            self.prune_twist_slice = self._bfs_pair(
                self.twist_move, self.udslice_move, 2187, 495, tuple(range(18))
            )
            self.prune_flip_slice = self._bfs_pair(
                self.flip_move, self.udslice_move, 2048, 495, tuple(range(18))
            )
            self.prune_cp_eslice = self._bfs_pair(
                self.cp_move, self.eslice_move, 40320, 24, tuple(range(10))
            )
            self.prune_ep_eslice = self._bfs_pair(
                self.ep_move, self.eslice_move, 40320, 24, tuple(range(10))
            )
            self._ready = True

    @staticmethod
    def _bfs_pair(
        move_a: np.ndarray,
        move_b: np.ndarray,
        size_a: int,
        size_b: int,
        move_indices: tuple[int, ...],
    ) -> np.ndarray:
        dist = np.full(size_a * size_b, -1, dtype=np.int8)
        dist[0] = 0
        frontier = np.array([0], dtype=np.int32)
        depth = 0
        while frontier.size > 0:
            a_idx = frontier // size_b
            b_idx = frontier % size_b
            next_list = []
            for m in move_indices:
                na = move_a[a_idx, m].astype(np.int32)
                nb = move_b[b_idx, m].astype(np.int32)
                nxt = na * size_b + nb
                unseen = nxt[dist[nxt] == -1]
                if unseen.size > 0:
                    dist[unseen] = depth + 1
                    next_list.append(unseen)
            if not next_list:
                break
            frontier = np.unique(np.concatenate(next_list))
            depth += 1
        return dist

    def solve(self, facelets: str, max_length: int = 24) -> list[str]:
        self._ensure_tables()
        cube = CubieCube.from_facelets(facelets)
        if cube.to_facelets() == SOLVED_FACELETS:
            return []

        twist0 = cube.get_twist()
        flip0 = cube.get_flip()
        slice0 = cube.get_udslice()

        best_solution: list[int] | None = None
        h0 = max(
            int(self.prune_twist_slice[twist0 * 495 + slice0]),
            int(self.prune_flip_slice[flip0 * 495 + slice0]),
        )

        p1_moves: list[int] = []

        def search_phase2(c2: CubieCube, max_p2: int) -> list[int] | None:
            cp0 = c2.get_cp()
            ep0 = c2.get_ud_ep()
            es0 = c2.get_eslice_perm()
            h2 = max(
                int(self.prune_cp_eslice[cp0 * 24 + es0]),
                int(self.prune_ep_eslice[ep0 * 24 + es0]),
            )
            if h2 > max_p2:
                return None

            p2_path: list[int] = []

            def dfs2(cp: int, ep: int, es: int, rem: int, last_face: int) -> bool:
                if cp == 0 and ep == 0 and es == 0:
                    return True
                h = max(
                    int(self.prune_cp_eslice[cp * 24 + es]),
                    int(self.prune_ep_eslice[ep * 24 + es]),
                )
                if h > rem:
                    return False
                for k, m in enumerate(PHASE2_MOVE_IDS):
                    face = m // 3
                    if face == last_face or (last_face - face == 3):
                        continue
                    ncp = int(self.cp_move[cp, k])
                    nep = int(self.ep_move[ep, k])
                    nes = int(self.eslice_move[es, k])
                    p2_path.append(m)
                    if dfs2(ncp, nep, nes, rem - 1, face):
                        return True
                    p2_path.pop()
                return False

            for depth2 in range(h2, max_p2 + 1):
                if dfs2(cp0, ep0, es0, depth2, -1):
                    return p2_path
            return None

        def dfs1(tw: int, fl: int, sl: int, rem: int, last_face: int) -> bool:
            nonlocal best_solution
            if rem == 0:
                if tw == 0 and fl == 0 and sl == 0:
                    c2 = cube.copy()
                    for mv in p1_moves:
                        c2 = c2.multiply(MOVE_CUBES[mv])
                    rem_budget = max_length - len(p1_moves)
                    sol2 = search_phase2(c2, min(14, rem_budget))
                    if sol2 is not None:
                        best_solution = p1_moves + sol2
                        return True
                return False

            h = max(
                int(self.prune_twist_slice[tw * 495 + sl]),
                int(self.prune_flip_slice[fl * 495 + sl]),
            )
            if h > rem:
                return False

            for m in range(18):
                face = m // 3
                if face == last_face or (last_face - face == 3):
                    continue
                ntw = int(self.twist_move[tw, m])
                nfl = int(self.flip_move[fl, m])
                nsl = int(self.udslice_move[sl, m])
                p1_moves.append(m)
                if dfs1(ntw, nfl, nsl, rem - 1, face):
                    return True
                p1_moves.pop()
            return False

        for depth1 in range(h0, max_length + 1):
            if dfs1(twist0, flip0, slice0, depth1, -1):
                break

        if best_solution is None:
            raise RuntimeError("Could not find solution within move budget")
        return [ALL_MOVES[m] for m in best_solution]


_SOLVER = KociembaSolver()


def solve_cube(facelets: str) -> list[str]:
    return _SOLVER.solve(facelets)


def sample_face_colors_from_jpeg(jpeg_bytes: bytes) -> list[list[int]]:
    """
    Sample 9 sticker RGB colors (3x3 row-major) from the center square ROI of a WebRTC JPEG.
    """
    if cv2 is None or not jpeg_bytes:
        raise RuntimeError("OpenCV unavailable or empty image")
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid JPEG frame")

    h, w, _ = bgr.shape
    side = int(min(h, w) * 0.48)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cell = max(6, side // 3)
    pad = max(2, cell // 4)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    samples: list[list[int]] = []
    for row in range(3):
        for col in range(3):
            cx0 = x0 + col * cell + pad
            cy0 = y0 + row * cell + pad
            cx1 = x0 + (col + 1) * cell - pad
            cy1 = y0 + (row + 1) * cell - pad
            patch = rgb[cy0:cy1, cx0:cx1]
            if patch.size == 0:
                samples.append([128, 128, 128])
            else:
                med = np.median(patch.reshape(-1, 3), axis=0)
                samples.append([int(med[0]), int(med[1]), int(med[2])])
    return samples


def classify_scanned_faces(
    face_rgb_samples: dict[str, list[list[int]]],
) -> tuple[str, dict[str, Any]]:
    """
    Match 54 sampled RGB stickers against the 6 scanned center stickers (index 4 of each face),
    enforcing 9 stickers per face via greedy nearest assignment.
    """
    missing = [f for f in FACE_ORDER if f not in face_rgb_samples or len(face_rgb_samples[f]) != 9]
    if missing:
        raise ValueError(f"Missing scanned faces: {', '.join(missing)}")

    centers = {f: np.array(face_rgb_samples[f][4], dtype=float) for f in FACE_ORDER}
    out = ["?"] * 54
    remaining = {f: 8 for f in FACE_ORDER}
    candidates: list[tuple[float, int, str]] = []

    for f_idx, f in enumerate(FACE_ORDER):
        out[f_idx * 9 + 4] = f
        for cell_idx in range(9):
            if cell_idx == 4:
                continue
            pos = f_idx * 9 + cell_idx
            rgb = np.array(face_rgb_samples[f][cell_idx], dtype=float)
            for target_face, c_rgb in centers.items():
                dist = float(np.linalg.norm(rgb - c_rgb))
                candidates.append((dist, pos, target_face))

    candidates.sort(key=lambda item: item[0])
    for _, pos, target_face in candidates:
        if out[pos] != "?" or remaining[target_face] <= 0:
            continue
        out[pos] = target_face
        remaining[target_face] -= 1

    facelets = "".join(out)
    valid = True
    error_msg = ""
    try:
        CubieCube.from_facelets(facelets)
    except ValueError as exc:
        valid = False
        error_msg = str(exc)

    return facelets, {
        "valid": valid,
        "error": error_msg,
        "center_rgb": {f: [int(v) for v in centers[f]] for f in FACE_ORDER},
    }


def compile_moves_to_arm_plan(moves: list[str]) -> list[dict[str, Any]]:
    """
    Compile Rubik's move notation into structured arm/claw/cradle manipulation steps.
    Note: Physical 3-DOF + claw execution requires a cube holder/cradle fixture for face turns.
    """
    plan: list[dict[str, Any]] = []
    for idx, mv in enumerate(moves):
        face = mv[0]
        mod = mv[1:] if len(mv) > 1 else ""
        degrees = 180 if mod == "2" else (-90 if mod == "'" else 90)
        plan.append(
            {
                "step": idx + 1,
                "move": mv,
                "face": face,
                "degrees": degrees,
                "actions": [
                    f"Align cube cradle to expose face {face}",
                    f"Grip face/layer with M4 claw",
                    f"Rotate {face} by {degrees:+d}°",
                    "Release M4 claw and retract",
                ],
            }
        )
    return plan
